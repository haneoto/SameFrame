"""ffmpeg / ffprobe 封装。

本模块只做一件事：把已验证可用的命令行参数固化下来。
所有调用都是**串行**的，同一时刻只有一个 ffmpeg 进程，不做并发解码。
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

from . import mpc_tonemap as mpc

_PTS_RE = re.compile(r"pts_time:([-\d.]+)")
_CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")

# 模式B 用到的色调映射开关
TONEMAP_AUTO = "auto"
TONEMAP_ALWAYS = "always"
TONEMAP_OFF = "off"
TONEMAP_MODES = (TONEMAP_AUTO, TONEMAP_ALWAYS, TONEMAP_OFF)

# 模式B 导出时强制按 HDR 处理的链（用于色彩标记丢失的片源）
FORCE_HDR_PREFIX = (
    "setparams=color_trc=smpte2084:color_primaries=bt2020:colorspace=bt2020nc,"
)

# SDR 目标亮度（PotPlayer 的「SDR 显示器亮度」/ MPC 的「SDR 亮度」对应项）：
# 它是假定的 SDR 显示设备白点亮度（尼特），不是成片增益。zscale 的 npl 是
# 线性光 1.0 对应的绝对亮度（尼特）；目标屏幕越亮（数值越大），同一 HDR
# 亮度分到的 SDR 码值越低，PNG 在普通查看器里看起来越暗：75 比 100 亮，
# 125 比 100 暗。方向和 PotPlayer / MPC 一致，所以直接令 npl = 尼特。
SDR_NITS_DEFAULT = 100
SDR_NITS_MIN = 50
SDR_NITS_MAX = 300

# HDR10 导出转换方式（对齐 MPC VR）：「元数据」Spline / 「固定值」固定 Hable。
HDR_METHOD_METADATA = mpc.METHOD_METADATA
HDR_METHOD_FIXED = mpc.METHOD_FIXED
HDR_METHODS = mpc.METHODS


def normalize_hdr_method(value) -> str:
    """只认已知的 HDR10 转换方式，读配置/外部调用给坏值回默认元数据。"""
    return value if isinstance(value, str) and value in HDR_METHODS else HDR_METHOD_METADATA


def normalize_sdr_nits(value) -> float:
    """把外部给的 SDR 亮度（尼特）规整到可用范围，坏值回落默认 100。"""
    try:
        nits = float(value)
    except (TypeError, ValueError):
        return float(SDR_NITS_DEFAULT)
    if not math.isfinite(nits) or nits <= 0:
        return float(SDR_NITS_DEFAULT)
    return min(max(nits, float(SDR_NITS_MIN)), float(SDR_NITS_MAX))


def _npl_text(sdr_nits) -> str:
    """SDR 目标亮度（尼特）→ zscale 的 npl：两者含义相同，直接取尼特值。"""
    nits = normalize_sdr_nits(sdr_nits)
    if abs(nits - SDR_NITS_DEFAULT) < 1e-9:
        return "100"
    return ("%.3f" % nits).rstrip("0").rstrip(".")


def tonemap_chain(sdr_nits=SDR_NITS_DEFAULT) -> str:
    """导出用 HDR→SDR 色调映射链（mobius，输出 rgb24），亮度可调。"""
    return (
        "zscale=t=linear:npl=%s,format=gbrpf32le,"
        "zscale=p=bt709,tonemap=tonemap=mobius:desat=0,"
        "zscale=t=bt709:m=bt709:r=tv,format=rgb24" % _npl_text(sdr_nits)
    )


def force_tonemap_chain(sdr_nits=SDR_NITS_DEFAULT) -> str:
    """色彩标记丢失的片源：先强行标成 HDR 再走同一套可调亮度的映射。"""
    return FORCE_HDR_PREFIX + tonemap_chain(sdr_nits)


# 导出 PNG（RGB）时用的色调映射链，与扫描用的灰度链分开写：
# 导出要的是观感，扫描要的是可比性，两者对 mobius/hable 的取舍不同。
TONEMAP_CHAIN = tonemap_chain(SDR_NITS_DEFAULT)
FORCE_TONEMAP_CHAIN = force_tonemap_chain(SDR_NITS_DEFAULT)

# Dolby Vision：所有配置档、模式 A/B 共用这一条 RPU-aware 链，不区分 Profile 5。
# - apply_dolbyvision=1：先让 libplacebo 应用 DV RPU（输出 BT.2020+PQ）；
# - bt.2390 + perceptual：再做 HDR→BT.709 SDR 的色调映射与感知色域压缩；
# - saturation=0.78：DV 专用的保守经验默认，不是 Dolby 标准或跨片通用值。
#   多组 Profile 5 片源对照中，0.78 的平均色差多数低于 1.0；残差随片源变化，
#   部分片源会偏亮/偏暗或让高饱和色降过头，因此只作为通用起点。
#   仅影响 DV，不碰 HDR10/HLG。
# - yuv420p10le：保留 10bit 中间结果，最后由独立的 format 滤镜转 rgb24；
#   当前 FFmpeg 的 libplacebo 不接受把 rgb24 写进它自己的 format 选项。
DV_SATURATION = 0.78
DV_LIBPLACEBO_CHAIN = (
    "libplacebo=apply_dolbyvision=1:tonemapping=bt.2390:gamut_mode=perceptual:"
    "saturation=%s:colorspace=bt709:color_primaries=bt709:color_trc=bt709:"
    "range=tv:format=yuv420p10le" % DV_SATURATION
)
DV_TONEMAP_CHAIN = DV_LIBPLACEBO_CHAIN + ",format=rgb24"
# 兼容旧名；模式 A 的 save_png 会在这条链后自行转 rgb24/裁缩。
DOVI_FILTER = DV_LIBPLACEBO_CHAIN

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _popen_kwargs() -> dict:
    """Windows 下让子进程不弹控制台窗口。

    打包成 --windowed 的 exe 之后本进程没有控制台，Windows 会给每个
    ffmpeg 子进程新建一个控制台窗口——分析时满屏乱闪就是这个原因。
    CREATE_NO_WINDOW 让子进程不分配控制台；STARTUPINFO 再把显示方式
    设成 SW_HIDE 兜底（某些情况下只给 creationflags 仍会闪一下）。
    """
    if os.name != "nt":
        return {}
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0          # SW_HIDE
    return {"creationflags": _CREATE_NO_WINDOW, "startupinfo": startup}


def _run(cmd: list[str], **kwargs):
    """跑一个外部命令，永远不弹窗口。所有子进程调用都走这里。"""
    return subprocess.run(cmd, **kwargs, **_popen_kwargs())


_CODEC_NAMES = {
    "hevc": "HEVC", "h264": "AVC", "av1": "AV1", "vp9": "VP9", "vp8": "VP8",
    "mpeg4": "MPEG-4", "mpeg2video": "MPEG-2", "prores": "ProRes",
    "dnxhd": "DNxHD", "vc1": "VC-1", "theora": "Theora",
}

_DEPTH_IN_PIX_FMT = re.compile(r"p(\d{1,2})(?:le|be)?$")
_DEPTH_IN_GRAY = re.compile(r"^(?:gray|ya)(\d{1,2})(?:le|be)?$")
_PIX_FMT_DEPTH = {
    "p010": 10, "p012": 12, "p016": 16, "p210": 10, "p216": 16,
    "nv20": 10, "nv15": 10, "nv24": 8, "rgba64": 16, "rgb48": 16,
    "rgb96": 32, "rgba128": 32, "gbrp16": 16, "gbrap16": 16,
}


def _app_dirs() -> list[str]:
    """exe 所在目录与源码根目录：ffmpeg 放在这里也能找到。"""
    dirs: list[str] = []
    if getattr(sys, "frozen", False):
        dirs.append(os.path.dirname(os.path.abspath(sys.executable)))
    dirs.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return dirs


def _tool(name: str) -> str:
    """定位可执行文件：环境变量 > PATH > 程序目录。"""
    env = os.environ.get("VSHOT_" + name.upper())
    if env and os.path.isfile(env):
        return env
    found = shutil.which(name)
    if found:
        return found
    exe_name = name + (".exe" if os.name == "nt" else "")
    for base in _app_dirs():
        cand = os.path.join(base, exe_name)
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        "找不到 %s，请安装 ffmpeg 或设置环境变量 VSHOT_%s" % (name, name.upper())
    )


def ffmpeg() -> str:
    return _tool("ffmpeg")


def ffprobe() -> str:
    return _tool("ffprobe")


def ffmpeg_path() -> str | None:
    """模式B 里用来判断「有没有装 ffmpeg」，找不到返回 None。"""
    try:
        return ffmpeg()
    except FileNotFoundError:
        return None


def ffprobe_path() -> str | None:
    try:
        return ffprobe()
    except FileNotFoundError:
        return None


# ---------------------------------------------------------------- 探测

@dataclass
class VideoInfo:
    path: str
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration: float = 0.0
    start_time: float = 0.0
    pix_fmt: str = ""
    color_transfer: str = ""
    color_primaries: str = ""
    color_range: str = ""
    color_space: str = ""
    profile: str = ""
    n_frames: int = 0
    dv_profile: int = -1          # Dolby Vision 配置档，-1 表示不是 DV
    dv_compat: int = -1           # dv_bl_signal_compatibility_id，0 = 无 HDR10 兼容层
    codec: str = ""
    rotation: int = 0
    dynamic_hdr: str = ""
    # HDR10 静态元数据（ffprobe 首帧 side_data）：MaxCLL / MaxFALL / mastering 最大亮度（尼特）
    max_cll: float = 0.0
    max_fall: float = 0.0
    max_mastering_nits: float = 0.0

    @property
    def is_dovi(self) -> bool:
        return self.dv_profile >= 0

    # ---- 以下几项供模式B（按帧号截图）的表格显示使用
    @property
    def dolby_vision(self) -> bool:
        return self.is_dovi

    @property
    def frame_count(self) -> int:
        return self.n_frames

    @property
    def resolution(self) -> str:
        if self.width and self.height:
            return "%dx%d" % (self.width, self.height)
        return "—"

    @property
    def codec_text(self) -> str:
        return _CODEC_NAMES.get(self.codec.lower(), self.codec.upper() or "—")

    @property
    def bit_depth(self) -> int:
        """从 pix_fmt 推断位深，认不出来返回 0。"""
        name = (self.pix_fmt or "").lower()
        if not name:
            return 0
        if name in _PIX_FMT_DEPTH:
            return _PIX_FMT_DEPTH[name]
        m = _DEPTH_IN_PIX_FMT.search(name) or _DEPTH_IN_GRAY.search(name)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                return 0
        return 8

    @property
    def bit_depth_text(self) -> str:
        depth = self.bit_depth
        return "%d bit" % depth if depth else "—"

    @property
    def color_text(self) -> str:
        if self.is_dovi:
            return "Dolby Vision"
        if self.dynamic_hdr:
            return self.dynamic_hdr
        transfer = self.color_transfer.lower()
        if transfer == "smpte2084":
            return "HDR10"
        if transfer == "arib-std-b67":
            return "HLG"
        if self.color_primaries.lower() == "bt2020":
            return "BT.2020 (SDR)"
        return "SDR"

    @property
    def duration_text(self) -> str:
        if self.duration <= 0:
            return "—"
        total = int(round(self.duration))
        return "%02d:%02d:%02d" % (total // 3600, total % 3600 // 60, total % 60)

    @property
    def is_dovi_p5(self) -> bool:
        """Profile 5 是 IPTPQc2 专有编码，没有兼容层。

        普通解码得到的是错误颜色（发灰发绿），做基准版会把整条流水线带偏，
        导出时必须走 libplacebo 才能还原。
        """
        return self.dv_profile == 5

    @property
    def is_hdr(self) -> bool:
        if self.is_dovi:
            return True
        return self.color_transfer.lower() in ("smpte2084", "arib-std-b67")

    @property
    def is_bt709(self) -> bool:
        return self.color_primaries.lower() in ("bt709", "") \
            and self.color_space.lower() in ("bt709", "")

    @property
    def matrix(self) -> str:
        """解码用的 YCbCr→RGB 矩阵名，供 scale 的 `in_color_matrix` 用。

        有标记就信标记；没有标记（大量重编码的 WEB-DL 都不写）按分辨率
        推断：高度 ≥ 720 用 bt709，否则 bt601。ffmpeg 自己遇到无标记一律
        按 bt601 处理，1080p 会整体偏红偏亮，和播放器对不上。
        """
        space = self.color_space.lower()
        if space in ("bt709", "bt470bg", "smpte170m", "bt2020nc", "bt2020c"):
            return space
        return "bt709" if self.height >= 720 else "bt470bg"

    @property
    def is_full_range(self) -> bool:
        """全范围（pc）流。按有限范围解码会整体发灰发绿，不适合做基准。"""
        return self.color_range.lower() in ("pc", "jpeg", "full")

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 0.0

    @property
    def label(self) -> str:
        bits = []
        if self.fps:
            bits.append("%gfps" % round(self.fps, 3))
        if self.is_dovi_p5:
            bits.append("DV5")
        elif self.is_hdr:
            bits.append("HDR")
        else:
            bits.append("SDR")
        if self.is_full_range:
            bits.append("全范围")
        return "_".join(bits)


def _rate(text: str) -> float:
    if not text:
        return 0.0
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            d = float(den)
            return float(num) / d if d else 0.0
        return float(text)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _probe_hdr_metadata(path: str) -> tuple[float, float, float]:
    """读首帧 side_data 里的 HDR10 静态元数据：(MaxCLL, MaxFALL, mastering 最大亮度)。"""
    cmd = [
        ffprobe(), "-v", "error", "-select_streams", "v:0",
        "-read_intervals", "%+#1", "-show_frames",
        "-show_entries", "frame=side_data_list", "-of", "json", path,
    ]
    try:
        r = _run(cmd, capture_output=True, text=True,
                 encoding="utf-8", errors="replace")
        if r.returncode != 0:
            return 0.0, 0.0, 0.0
        frames = json.loads(r.stdout or "{}").get("frames") or []
        if not frames:
            return 0.0, 0.0, 0.0
    except (OSError, ValueError, RuntimeError):
        return 0.0, 0.0, 0.0
    max_cll = max_fall = mastering = 0.0
    for item in frames[0].get("side_data_list") or []:
        name = str(item.get("side_data_type") or "")
        if name == "Mastering display metadata":
            mastering = _rate(str(item.get("max_luminance") or ""))
        elif name == "Content light level metadata":
            max_cll = _rate(str(item.get("max_content") or ""))
            max_fall = _rate(str(item.get("max_average") or ""))
    return max_cll, max_fall, mastering


def probe(path: str) -> VideoInfo:
    """读流信息。只读头部，不解码，几十毫秒。"""
    cmd = [
        ffprobe(), "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,duration,"
        "start_time,pix_fmt,color_transfer,color_primaries,color_range,"
        "color_space,profile,nb_frames,codec_name"
        ":stream_side_data=side_data_type,dv_profile,dv_level,"
        "dv_bl_signal_compatibility_id,rotation",
        "-show_entries", "format=duration,start_time",
        "-of", "json", path,
    ]
    r = _run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("无法读取视频信息: %s\n%s" % (path, r.stderr[:400]))
    data = json.loads(r.stdout or "{}")
    streams = data.get("streams") or [{}]
    s = streams[0]
    fmt = data.get("format") or {}

    fps = _rate(s.get("avg_frame_rate") or "") or _rate(s.get("r_frame_rate") or "")
    duration = 0.0
    for raw in (s.get("duration"), fmt.get("duration")):
        try:
            if raw not in (None, "N/A", ""):
                duration = float(raw)
                break
        except (TypeError, ValueError):
            continue
    start = 0.0
    for raw in (s.get("start_time"), fmt.get("start_time")):
        try:
            if raw not in (None, "N/A", ""):
                start = float(raw)
                break
        except (TypeError, ValueError):
            continue
    try:
        n_frames = int(s.get("nb_frames") or 0)
    except (TypeError, ValueError):
        n_frames = 0
    if not n_frames and fps and duration:
        n_frames = int(round(duration * fps))

    dv_profile, dv_compat = -1, -1
    rotation = 0
    for item in (s.get("side_data_list") or []):
        name = str(item.get("side_data_type") or "")
        if name.startswith("DOVI"):
            try:
                dv_profile = int(item.get("dv_profile", -1))
            except (TypeError, ValueError):
                dv_profile = -1
            try:
                dv_compat = int(item.get("dv_bl_signal_compatibility_id", -1))
            except (TypeError, ValueError):
                dv_compat = -1
        elif name.lower().startswith("display matrix"):
            try:
                rotation = int(round(float(item.get("rotation", 0))))
            except (TypeError, ValueError):
                rotation = 0
    tags = s.get("tags") or {}
    if str(tags.get("rotate") or "").strip() in ("90", "180", "270"):
        rotation = int(str(tags["rotate"]).strip())

    width = int(s.get("width") or 0)
    height = int(s.get("height") or 0)
    if rotation in (90, 270):
        width, height = height, width

    info = VideoInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        start_time=start,
        pix_fmt=str(s.get("pix_fmt") or ""),
        color_transfer=str(s.get("color_transfer") or ""),
        color_primaries=str(s.get("color_primaries") or ""),
        color_range=str(s.get("color_range") or ""),
        color_space=str(s.get("color_space") or ""),
        profile=str(s.get("profile") or ""),
        n_frames=n_frames,
        dv_profile=dv_profile,
        dv_compat=dv_compat,
        codec=str(s.get("codec_name") or ""),
        rotation=rotation,
    )
    if info.color_transfer.lower() == "smpte2084" and not info.is_dovi:
        info.max_cll, info.max_fall, info.max_mastering_nits = _probe_hdr_metadata(path)
    return info


# ---------------------------------------------------------------- 取帧

def scan_filter(w: int, h: int, info: VideoInfo | None = None,
                tonemap: bool = True) -> str:
    """统一画布：按比例缩放到 w×h 内再补黑边。

    不同版本画幅可能不同，补黑边后所有版本坐标一致，NCC 才有可比性。
    补出来的黑边是常数，对跳变量没有影响。

    HDR10 片源先转 SDR 再转灰度，与 SDR 基准版的相似度能从 0.979 提到
    0.998，代价约 +20% 解码时间。Dolby Vision 不走这条路——libplacebo
    要慢 3.5 倍，而相似度本来就够高，只在导出成图时才需要它。
    """
    base = (
        "scale=%d:%d:force_original_aspect_ratio=decrease,"
        "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1" % (w, h, w, h)
    )
    if tonemap and info is not None and info.is_hdr and not info.is_dovi:
        base += "," + HDR_FILTER
    return base + ",format=gray"


# Dolby Vision Profile 5 是 IPTPQc2 专有编码，没有 HDR10 兼容层，
# 普通解码得到的是错误颜色（发灰发绿）。Profile 7/8 等虽有兼容基础层，
# 也仍有 DV RPU；所有 DV 都必须先走上方同一条 DV_LIBPLACEBO_CHAIN，
# 不能按普通 HDR10 套旧 zscale/hable。
def hdr_tonemap_chain(sdr_nits=SDR_NITS_DEFAULT) -> str:
    """扫描/导出通用的 HDR→SDR 链（hable，输出 yuv420p），亮度可调。"""
    return (
        "zscale=t=linear:npl=%s,format=gbrpf32le,"
        "zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
        "zscale=t=bt709:m=bt709:r=tv,format=yuv420p" % _npl_text(sdr_nits)
    )


# 扫描比对用的默认链（固定 100 尼特，不随导出亮度变化）
HDR_FILTER = hdr_tonemap_chain(SDR_NITS_DEFAULT)


def hdr_filter(info: VideoInfo | None, sdr_nits=SDR_NITS_DEFAULT) -> str:
    """按片源类型挑 HDR→SDR 转换链。SDR 返回空串。

    所有 Dolby Vision 配置档都走同一条 RPU-aware libplacebo 链，不受 sdr_nits
    影响；sdr_nits 只影响非 DV 的 HDR10/HLG zscale+hable 链。"""
    if info is None or not info.is_hdr:
        return ""
    return DOVI_FILTER if info.is_dovi else hdr_tonemap_chain(sdr_nits)


def grab_frame(path: str, t: float, w: int = 240, h: int = 136,
               info: VideoInfo | None = None, tonemap: bool = True):
    """精确取 t 时刻的**第一帧**（pts >= t 的那一帧）。

    返回 (灰度帧, 实际 pts)；取不到返回 None。
    `-copyts` 让 showinfo 报出绝对时间戳，用来确认到底落在哪一帧。

    与 window_frames 用的是同一套 `-copyts` 时间基准，可以直接对齐。
    """
    if t < 0:
        t = 0.0
    cmd = [
        ffmpeg(), "-hide_banner", "-nostdin", "-v", "info",
        "-copyts", "-ss", "%.3f" % t, "-i", path, "-frames:v", "1",
        "-an", "-sn", "-vf", scan_filter(w, h, info, tonemap) + ",showinfo",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    r = _run(cmd, capture_output=True)
    if len(r.stdout) < w * h:
        return None
    frame = np.frombuffer(r.stdout[: w * h], dtype=np.uint8).reshape(h, w)
    err = r.stderr.decode("utf-8", "replace")
    m = _PTS_RE.search(err)
    pts = float(m.group(1)) if m else t
    return frame.astype(np.float32), pts


def frame_at_in_window(path: str, t: float, radius: float,
                       w: int = 240, h: int = 136,
                       info: VideoInfo | None = None, tonemap: bool = True):
    """在 t±radius 的窗口里取离 t 最近的那一帧。

    与 window_frames 走完全相同的命令行（-ss 在 -i 前），
    因此像素与时间戳都能和窗口扫描结果严格对齐。
    """
    frames, pts = window_frames(path, t - radius, 2 * radius, w, h,
                                info, tonemap)
    if len(frames) == 0:
        return None
    k = int(np.argmin(np.abs(pts - t)))
    return frames[k], float(pts[k])


def window_frames(path: str, start: float, dur: float,
                  w: int = 240, h: int = 136,
                  info: VideoInfo | None = None, tonemap: bool = True):
    """取 [start, start+dur) 内的连续帧。

    返回 (帧数组 (n,h,w) float32, 绝对 pts 数组 (n,))。

    必须用 `-copyts`：不加它时 ffmpeg 把 `-ss` 之后的第一个时间戳归零，
    并且**会把首帧输出两次**，于是整窗的时间标签比实际画面超前整整一帧
    （实测 25fps 差 0.040 秒，正好一帧）。这会让「窗口里第 k 帧」和
    「按 pts 导出的图」指向相邻的两个镜头，切点两侧尤其致命。
    加 `-copyts` 后 showinfo 直接给出绝对 pts，首帧不再重复，
    标签与画面严格对应（导出落点差 ≤0.002 秒，只剩取整误差）。
    相应地，`-to` 要用绝对结束时刻，不能用 `-t` 的时长。
    """
    start = max(0.0, float(start))
    dur = max(0.0, float(dur))
    if dur <= 0:
        return np.zeros((0, h, w), dtype=np.float32), np.zeros((0,), dtype=np.float64)
    cmd = [
        ffmpeg(), "-hide_banner", "-nostdin", "-v", "info", "-copyts",
        "-ss", "%.3f" % start, "-i", path, "-to", "%.3f" % (start + dur),
        "-an", "-sn", "-vf", scan_filter(w, h, info, tonemap) + ",showinfo",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    r = _run(cmd, capture_output=True)
    err = r.stderr.decode("utf-8", "replace")
    local = [float(x) for x in _PTS_RE.findall(err)]
    size = w * h
    n = len(r.stdout) // size
    n = min(n, len(local)) if local else n
    if n <= 0:
        return np.zeros((0, h, w), dtype=np.float32), np.zeros((0,), dtype=np.float64)
    frames = np.frombuffer(r.stdout[: n * size], dtype=np.uint8)
    frames = frames.reshape(n, h, w).astype(np.float32)
    if local:
        pts = np.array(local[:n], dtype=np.float64)
    else:
        fps = 25.0
        pts = start + np.arange(n, dtype=np.float64) / fps
    return frames, pts


def audio_mono(path: str, sr: int = 8000, limit: float = 0.0) -> np.ndarray:
    """整轨音频解码成单声道 float32。

    注意：MP4/MKV 里音视频包是交错存放的，`-vn` 只是丢弃视频，
    数据仍然要从头读到尾。4 GB 的 4K 文件冷缓存下要 70 秒，
    所以只在兜底时用，正常对齐走 audio_window。
    """
    cmd = [ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", "-i", path,
           "-vn", "-sn"]
    if limit > 0:
        cmd += ["-t", "%.1f" % limit]
    cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    r = _run(cmd, capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def audio_window(path: str, start: float, duration: float,
                 sr: int = 8000) -> np.ndarray:
    """只取中间一小段音频，单声道 float32。

    `-ss` 放在 `-i` 前面走的是索引 seek，只读索引和几个关键帧，
    不碰前面的数据。这是对齐能不再整轨读盘的关键：4 GB 文件上
    取 60 秒只要 0.1 秒，整轨要 70 秒。
    """
    if duration <= 0:
        return np.zeros(0, dtype=np.float32)
    cmd = [ffmpeg(), "-hide_banner", "-nostdin", "-v", "error",
           "-ss", "%.3f" % max(0.0, start), "-i", path,
           "-vn", "-sn", "-t", "%.3f" % duration,
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    r = _run(cmd, capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


# ------------------------------------------------- 黑边探测

@dataclass
class Crop:
    """有效画面区域。左右上下各去掉多少像素。"""

    width: int
    height: int
    left: int
    top: int

    @property
    def ratio(self) -> float:
        return self.width / self.height if self.height else 0.0


# 黑边判定：解码成灰度后黑边像素应为 0 附近，且整行/整列几乎全是黑。
# 不能用「行/列平均亮度低」：暗场画面边缘本来就发黑（实测均值 15~24、
# 但仍有 4~70 的像素），按均值会被当成黑边裁掉，再放大后画面就偏了。
_BLACK_PIXEL = 2       # 灰度 ≤ 2 视为黑
_BLACK_ALLOW = 0.05    # 一行/列里允许的非黑像素比例（编码振铃）


def content_bounds(frame: np.ndarray) -> Crop | None:
    """从一帧灰度图找有效画面边界（排除四周纯黑边）。全黑帧返回 None。"""
    if frame.ndim != 2 or not frame.size:
        return None
    dark = frame <= _BLACK_PIXEL
    rows = np.flatnonzero(dark.mean(axis=1) < 1.0 - _BLACK_ALLOW)
    cols = np.flatnonzero(dark.mean(axis=0) < 1.0 - _BLACK_ALLOW)
    if not len(rows) or not len(cols):
        return None
    left = int(cols[0])
    right = int(cols[-1])
    top = int(rows[0])
    bottom = int(rows[-1])
    return Crop(right - left + 1, bottom - top + 1, left, top)


def union_crop(a: Crop | None, b: Crop | None) -> Crop | None:
    """两个有效画面区域的并集（包围盒）。"""
    if a is None:
        return b
    if b is None:
        return a
    left = min(a.left, b.left)
    top = min(a.top, b.top)
    right = max(a.left + a.width, b.left + b.width)
    bottom = max(a.top + a.height, b.top + b.height)
    return Crop(right - left, bottom - top, left, top)


def detect_crop(path: str, width: int, height: int, at: float = 0.0,
                seconds: float = 0.2) -> Crop | None:
    """探测有效画面区域，去掉四周黑边。探测不到返回 None。

    不用 cropdetect：它的 round 参数把宽高按 2 对齐**向下取整**，实测把
    817 行的画面报成 816，凭空少一行真实内容，各版本一缩放就差半像素。
    这里直接解几帧灰度图，按行、列里「非黑像素」找边界，精度就是像素本身。

    黑边要求整行/列几乎全是纯黑（见 `_BLACK_PIXEL` / `_BLACK_ALLOW`），
    不是平均亮度低——暗场画面边缘发黑但仍有细节，不能当黑边裁掉。

    多帧取**并集**：单帧碰到暗场或纯色镜头会把边界算窄，取并集只会往外
    扩，不会把真实画面裁掉。`seconds` 秒（默认 0.2 秒 ≈ 5 帧）足够。

    灰度只用来判边界，与色彩矩阵无关，所以这里不需要颜色标记。
    """
    if width <= 0 or height <= 0:
        return None
    cmd = [ffmpeg(), "-hide_banner", "-nostdin", "-v", "error"]
    if at > 0:
        cmd += ["-ss", "%.3f" % at]
    cmd += ["-i", path, "-t", "%.2f" % max(0.1, seconds), "-an", "-sn",
            "-vf", "format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    r = _run(cmd, capture_output=True)
    data = r.stdout or b""
    size = width * height
    if len(data) < size:
        return None

    bounds: Crop | None = None
    for off in range(0, len(data) - size + 1, size):
        frame = np.frombuffer(data[off:off + size], dtype=np.uint8)
        frame = frame.reshape(height, width)
        bounds = union_crop(bounds, content_bounds(frame))
    return bounds


# 小于这个厚度的黑边不裁：几像素的黑边多是编码/缩放残留，不是 letterbox
_MIN_BAR_RATIO = 0.005
_MIN_BAR_PX = 8


def min_bar(dimension: int) -> int:
    """一条边上的黑边至少这么厚才值得裁。"""
    return max(_MIN_BAR_PX, int(round(max(0, dimension) * _MIN_BAR_RATIO)))


def trim_small_bars(crop: Crop, src_w: int, src_h: int) -> Crop | None:
    """只保留真正的 letterbox/pillarbox，细黑边还原成画面。

    每条边单独判断：厚度不到 `min_bar()` 就当作没有黑边。四条边都不算
    黑边时返回 None，表示整帧就是有效画面——这种片子不做任何裁切，
    免得几像素的边把各版本画面裁得对不齐。
    """
    if src_w <= 0 or src_h <= 0 or crop.width <= 0 or crop.height <= 0:
        return crop
    left = max(0, crop.left)
    top = max(0, crop.top)
    right = max(0, src_w - crop.left - crop.width)
    bottom = max(0, src_h - crop.top - crop.height)

    if left < min_bar(src_w):
        left = 0
    if right < min_bar(src_w):
        right = 0
    if top < min_bar(src_h):
        top = 0
    if bottom < min_bar(src_h):
        bottom = 0

    if left == 0 and top == 0 and right == 0 and bottom == 0:
        return None
    return Crop(src_w - left - right, src_h - top - bottom, left, top)


def probe_crop(info: VideoInfo, attempts: int = 5,
               at: float | None = None) -> Crop | None:
    """探测有效画面区域（去四周黑边）。

    只认 letterbox/pillarbox 那种整条的黑边：一条边厚度不到
    `min_bar()`（约 0.5% 或 8 像素）就当作没有，返回 None，调用方按整帧
    缩放处理。探测失败（全黑/纯色镜头）同样返回 None。

    `at` 给定（秒）时只看这一刻附近的画面——模式B 用它只在要截取的那一帧
    上做判断。不给才按片长比例抽几个时间点（模式A 多版本比对齐时用）。
    暗场画面的边缘本来就可能发黑，拿别的时间点的暗场去裁当前帧会把正常
    画面当成黑边裁掉、再放大，结果就是画面被放大、黑边变窄。
    """
    src_w = info.width
    src_h = info.height
    if src_w <= 0 or src_h <= 0:
        return None
    if at is not None:
        spots = [max(0.0, float(at))]
    else:
        duration = (info.duration or 0.0) or 0.0
        # 避开片头片尾：那里常有纯黑或纯白，扫不出边界
        ratios = (0.18, 0.35, 0.5, 0.65, 0.82, 0.27, 0.43, 0.58, 0.73, 0.91)
        spots = [duration * r for r in ratios[:attempts]] if duration else [0.0]
    bounds: Crop | None = None
    for t in spots:
        got = detect_crop(info.path, src_w, src_h, at=max(0.0, t), seconds=0.2)
        if got is None or got.width < 16 or got.height < 16:
            continue
        bounds = union_crop(bounds, got)
    if bounds is None:
        return None
    return trim_small_bars(bounds, src_w, src_h)


def content_filter(crop: Crop | None, w: int, h: int,
                   keep_bars: bool = True,
                   matrix: str | None = None,
                   depth: int = 8,
                   full_range: bool = False) -> str:
    """把有效画面放进 w×h 画布。

    crop 为空时按原画面等比缩放。`keep_bars=True` 时等比放大后补黑边
    （画面完整、不变形）；`keep_bars=False` 时等比放大到**填满**画布再
    居中裁掉超出部分——不拉伸、不改变画面比例，只是裁掉一点边。

    两种方式都不做非等比拉伸：拉伸会让各版本因为画幅比不同而出现不同
    程度的形变，放大后逐像素对比就没意义了。

    `matrix` 给了就在缩放里显式指定 `in_color_matrix`，避免 ffmpeg 对
    无标记的流一律按 bt601 解释（1080p 会偏红偏亮，与播放器不一致）。
    `full_range` 为真时按 pc 范围解码，否则按 tv。

    crop 的宽高或偏移是奇数时，先转 yuv444 再裁：yuv420 的色度平面是
    半分辨率，奇数裁切点会让色度错半像素，实测画面会整体缩掉 2~4 行。
    转 444 保住原色深（`depth`），代价只有一帧的内存拷贝。

    用 `flags=bicubic+accurate_rnd+full_chroma_int`：
    bicubic 是播放器视频处理器的常见默认核，比 bilinear 锐、比 lanczos
    少一圈振铃；accurate_rnd 和 full_chroma_int 让色度插值接近 GPU。
    """
    flags = "flags=bicubic+accurate_rnd+full_chroma_int"
    if matrix:
        flags += ":in_color_matrix=%s:in_range=%s" % (
            matrix, "pc" if full_range else "tv")
    base = ""
    if crop is not None:
        if crop.width % 2 or crop.height % 2 or crop.left % 2 or crop.top % 2:
            base = "format=yuv444p%s," % ("10le" if depth > 8 else "")
        base += "crop=%d:%d:%d:%d," % (crop.width, crop.height,
                                       crop.left, crop.top)
    if keep_bars:
        # 等比缩放 + 居中补黑边：画面完整，不裁不拉
        return (base + "scale=%d:%d:force_original_aspect_ratio=decrease:%s,"
                "pad=%d:%d:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
                % (w, h, flags, w, h))
    # 等比放大到填满 + 居中裁切：不拉伸，只裁掉多出来的边
    return (base + "scale=%d:%d:force_original_aspect_ratio=increase:%s,"
            "crop=%d:%d,setsar=1" % (w, h, flags, w, h))


# ------------------------------------------------- MPC VR 兼容导出（HDR10）

def _use_mpc_export(info: VideoInfo | None, mode: str) -> bool:
    """HDR10（PQ）导出是否走 MPC VR 兼容链（元数据 Spline / 固定值 Hable）；HLG / DV / 强制映射不走这里。"""
    return (mode != TONEMAP_OFF and info is not None and not info.is_dovi
            and info.is_hdr and info.color_transfer.lower() == "smpte2084"
            and info.rotation == 0)


def _decode_mpc_rgb8(info: VideoInfo, timestamp: str, sdr_nits,
                    hdr_method: str = HDR_METHOD_METADATA):
    """解码一帧为 PQ RGB48，再按 MPC 元数据 Spline 或固定值 Hable 转 8bit SDR。返回 (rgb8, 错误)。"""
    width, height = int(info.width), int(info.height)
    display_nits = normalize_sdr_nits(sdr_nits)
    content_peak = mpc.peak_nits(info.max_cll, info.max_mastering_nits, display_nits)
    in_range = "pc" if info.is_full_range else "tv"
    vf = ("scale=in_range=%s:out_range=pc:in_color_matrix=bt2020nc:"
          "out_color_matrix=bt2020,format=rgb48le" % in_range)
    cmd = [
        ffmpeg(), "-hide_banner", "-nostdin", "-v", "error",
        "-ss", timestamp, "-i", info.path, "-map", "0:v:0",
        "-frames:v", "1", "-an", "-sn", "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "rgb48le", "pipe:1",
    ]
    try:
        r = _run(cmd, capture_output=True)
    except Exception as exc:  # noqa: BLE001 - 交给旧链兜底
        return None, "MPC 取帧失败: %s" % exc
    err = (r.stderr or b"")
    err = err.decode("utf-8", "replace").strip() if isinstance(err, bytes) else str(err).strip()
    raw = r.stdout or b""
    expected = width * height * 3 * 2
    if r.returncode != 0 or len(raw) < expected or width <= 0 or height <= 0:
        return None, "MPC 取帧失败: %s" % (err[:300] or "rawvideo 长度不足")
    try:
        rgb48 = np.frombuffer(raw, dtype="<u2", count=width * height * 3).reshape(height, width, 3)
        method = normalize_hdr_method(hdr_method)
        rgb8 = mpc.tonemap_frame_rgb48(rgb48, display_nits, content_peak, method=method)
    except Exception as exc:  # noqa: BLE001
        return None, "MPC 色调映射失败: %s" % exc
    return rgb8, ""


def _save_mpc_rgb_png(rgb8, destination: str, canvas: tuple[int, int] | None,
                      crop: Crop | None, keep_bars: bool) -> tuple[bool, str]:
    """把 SDR RGB 写成 PNG；给画布时复用 content_filter 做等比缩放/补边/裁切。"""
    h, w = rgb8.shape[:2]
    if canvas is not None:
        cw, ch = int(canvas[0]), int(canvas[1])
        if cw > 0 and ch > 0 and not (cw == w and ch == h and crop is None):
            vf = content_filter(crop, cw, ch, keep_bars, matrix=None,
                                depth=8, full_range=True) + ",format=rgb24"
            cmd = [
                ffmpeg(), "-hide_banner", "-nostdin", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-video_size", "%dx%d" % (w, h), "-i", "pipe:0",
                "-frames:v", "1", "-vf", vf, "-c:v", "png",
                "-compression_level", "3", "-pix_fmt", "rgb24",
                "-y", str(destination),
            ]
            try:
                r = _run(cmd, input=np.ascontiguousarray(rgb8).tobytes(), capture_output=True)
            except Exception as exc:  # noqa: BLE001
                return False, "MPC 画布缩放失败: %s" % exc
            if r.returncode == 0 and os.path.isfile(destination) and os.path.getsize(destination) > 0:
                return True, ""
            err = (r.stderr or b"").decode("utf-8", "replace").strip() if isinstance(r.stderr, bytes) else str(r.stderr or "")
            return False, "MPC 画布缩放失败: %s" % err[:300]
    try:
        from PIL import Image
        Image.fromarray(rgb8, "RGB").save(destination, format="PNG", compress_level=3)
    except Exception as exc:  # noqa: BLE001
        return False, "MPC PNG 写入失败: %s" % exc
    return os.path.isfile(destination) and os.path.getsize(destination) > 0, ""


def _extract_frame_mpc(info: VideoInfo, frame: int, destination: str,
                       seek_fps: float | None, canvas: tuple[int, int] | None,
                       crop: Crop | None, keep_bars: bool, sdr_nits,
                       hdr_method: str = HDR_METHOD_METADATA) -> tuple[bool, str]:
    fps = seek_fps or info.fps or 25.0
    rgb8, err = _decode_mpc_rgb8(info, "%.6f" % (frame / fps), sdr_nits, hdr_method)
    if rgb8 is None:
        return False, err
    return _save_mpc_rgb_png(rgb8, destination, canvas, crop, keep_bars)


def _save_png_mpc(path: str, t: float, out: str, info: VideoInfo,
                  canvas: tuple[int, int] | None, crop: Crop | None,
                  keep_bars: bool, sdr_nits,
                  hdr_method: str = HDR_METHOD_METADATA) -> tuple[bool, str]:
    rgb8, err = _decode_mpc_rgb8(info, "%.3f" % max(0.0, t), sdr_nits, hdr_method)
    if rgb8 is None:
        return False, err
    return _save_mpc_rgb_png(rgb8, out, canvas, crop, keep_bars)


# ------------------------------------------------- 模式B：按帧号导出单帧

@dataclass
class ExtractResult:
    """一次截图的结果。message 为空表示正常。"""

    frame: int
    ok: bool
    message: str = ""


def _tonemap_chain(info: VideoInfo, mode: str,
                   sdr_nits=SDR_NITS_DEFAULT) -> str | None:
    """按模式挑导出用的色调映射链。None 表示不映射。

    非 DV 的链以 rgb24 结束；DV 返回保留 10bit YUV 的 DV_LIBPLACEBO_CHAIN，
    由 screenshot_filter 决定何时转 rgb24（有画布时先缩放再转，保证模式 A/B
    同一滤镜顺序）。sdr_nits 只影响 HDR10/HLG（及强制 HDR），不影响 DV。
    """
    if mode == TONEMAP_OFF:
        return None
    if mode == TONEMAP_ALWAYS:
        if info.is_dovi:
            return DV_LIBPLACEBO_CHAIN
        if info.is_hdr:
            return tonemap_chain(sdr_nits)
        # 色彩标记丢失的 HDR 片源：先强行标成 HDR 再映射
        return force_tonemap_chain(sdr_nits)
    if not info.is_hdr:
        return None
    return DV_LIBPLACEBO_CHAIN if info.is_dovi else tonemap_chain(sdr_nits)


def out_of_range_message(frame: int, info: VideoInfo,
                         seek_fps: float | None = None) -> str | None:
    """帧号是否超出片长。没超返回 None。"""
    fps = seek_fps or info.fps or 25.0
    if info.n_frames and frame >= info.n_frames:
        return "超出视频总帧数（共 %d 帧）" % info.n_frames
    if info.duration and fps > 0 and frame / fps > info.duration + 1e-6:
        return "按 %g fps 换算为 %.3f 秒，超出视频时长（%.3f 秒）" % (
            fps, frame / fps, info.duration)
    return None


def screenshot_filter(info: VideoInfo, mode: str = TONEMAP_AUTO,
                      canvas: tuple[int, int] | None = None,
                      crop: Crop | None = None,
                      keep_bars: bool = True,
                      sdr_nits=SDR_NITS_DEFAULT) -> str | None:
    """模式B 单帧导出的完整滤镜串：色调映射在前，统一画布在后。

    canvas=None（没勾「统一输出尺寸」）时只返回色调映射链，与旧行为一致；
    SDR 且不需要映射时返回 None，ffmpeg 不加 -vf。
    给了 canvas：先按 crop 裁掉自身黑边，再等比缩放到画布，keep_bars
    决定补黑边还是填满裁边——与模式A 的 save_png 用同一套 content_filter。
    sdr_nits 是 HDR→SDR 的目标亮度（尼特），只影响需要色调映射的片源。
    """
    chain = _tonemap_chain(info, mode, sdr_nits)
    if canvas is None:
        if chain and info.is_dovi:
            return chain + ",format=rgb24"
        return chain
    parts: list[str] = []
    if chain:
        parts.append(chain)
    # 与 save_png 一致：已经过色调映射链（输出 rgb24）就不再指定矩阵；
    # 直接裁缩 yuv 时按片源矩阵解码，无标记的 1080p 才不会偏红。
    matrix = None if chain else info.matrix
    parts.append(content_filter(
        crop, canvas[0], canvas[1], keep_bars,
        matrix=matrix, depth=info.bit_depth or 8,
        full_range=info.is_full_range))
    parts.append("format=rgb24")
    return ",".join(parts)


def _run_extract(info: VideoInfo, frame: int, destination: str,
                 seek_fps: float | None, vf: str | None) -> tuple[bool, str]:
    fps = seek_fps or info.fps or 25.0
    timestamp = "%.6f" % (frame / fps)
    cmd = [
        ffmpeg(), "-hide_banner", "-nostdin", "-v", "error",
        "-ss", timestamp, "-i", info.path, "-map", "0:v:0", "-frames:v", "1",
        "-an", "-sn", "-c:v", "png", "-pix_fmt", "rgb24",
    ]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-y", destination]
    r = _run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode == 0 and os.path.isfile(destination) \
            and os.path.getsize(destination) > 0:
        return True, ""
    return False, (r.stderr or "").strip()[:400]


def _extract_frame_by_decode(info: VideoInfo, frame: int, destination: str,
                             vf: str | None) -> tuple[bool, str]:
    """兜底：不解 seek，从头解码到第 frame 帧。慢，但不会因关键帧缺失而失手。"""
    cmd = [
        ffmpeg(), "-hide_banner", "-nostdin", "-v", "error",
        "-i", info.path, "-map", "0:v:0",
        "-vf", ("select=eq(n\\,%d)" % frame) + (("," + vf) if vf else ""),
        "-frames:v", "1", "-an", "-sn", "-c:v", "png", "-pix_fmt", "rgb24",
        "-y", destination,
    ]
    r = _run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode == 0 and os.path.isfile(destination) \
            and os.path.getsize(destination) > 0:
        return True, ""
    return False, (r.stderr or "").strip()[:400]


def extract_frame_with_retry(info: VideoInfo, frame: int, destination,
                             seek_fps: float | None = None,
                             tonemap: str = TONEMAP_AUTO,
                             canvas: tuple[int, int] | None = None,
                             crop: Crop | None = None,
                             keep_bars: bool = True,
                             sdr_nits=SDR_NITS_DEFAULT,
                             hdr_method: str = HDR_METHOD_METADATA) -> ExtractResult:
    """按帧号导出一张 PNG。先快 seek，失败再全解码兜底。

    给了 canvas 就统一到该尺寸：先按 crop 裁掉自身黑边，再等比缩放到
    画布，keep_bars 决定补黑边还是填满裁边；crop 为 None 时按整帧缩放。
    不传 canvas 时按原分辨率导出。
    sdr_nits 是假定的 SDR 显示器白点亮度（尼特）：越大成片越暗、越小越亮；
    不映射时无影响。HDR10 开启映射时走 MPC VR「元数据」
    兼容链（元数据 Spline / 固定值 Hable，见 mpc_tonemap.py），失败或其他类型自动退回原 zscale 链。
    """
    frame = int(frame)
    if frame < 0:
        return ExtractResult(frame, False, "帧号不能为负")
    over = out_of_range_message(frame, info, seek_fps)
    if over:
        return ExtractResult(frame, False, over)

    mode = tonemap if tonemap in TONEMAP_MODES else TONEMAP_AUTO
    if _use_mpc_export(info, mode):
        mpc_ok, _mpc_err = _extract_frame_mpc(
            info, frame, destination, seek_fps, canvas, crop, keep_bars, sdr_nits,
            hdr_method)
        if mpc_ok:
            return ExtractResult(frame, True)
    chain = _tonemap_chain(info, mode, sdr_nits)
    vf = screenshot_filter(info, mode, canvas, crop, keep_bars, sdr_nits)
    destination = str(destination)
    ok, err = _run_extract(info, frame, destination, seek_fps, vf)
    if ok:
        return ExtractResult(frame, True)
    if info.is_dovi and chain:
        # DV 链偶尔在单帧上失败，退回普通链还能出一张（颜色会偏，但比没有好）。
        # 统一画布的滤镜仍要保留，只是不再做色调映射。
        raw_vf = screenshot_filter(info, TONEMAP_OFF, canvas, crop, keep_bars)
        ok, err2 = _run_extract(info, frame, destination, seek_fps, raw_vf)
        if ok:
            return ExtractResult(frame, True, "色调映射失败，已按原始色值导出")
        err = err2 or err
    ok, err2 = _extract_frame_by_decode(info, frame, destination, vf)
    if ok:
        return ExtractResult(frame, True, "已改用全解码取帧")
    return ExtractResult(frame, False, err2 or err or "导出失败")


def save_png(path: str, t: float, out: str, tonemap: bool = False,
             info: VideoInfo | None = None, canvas: tuple[int, int] | None = None,
             crop: Crop | None = None, keep_bars: bool = True,
             sdr_nits=SDR_NITS_DEFAULT,
             hdr_method: str = HDR_METHOD_METADATA) -> bool:
    """导出 PNG。默认按原分辨率；给了 canvas 就统一到那个尺寸。

    HDR / Dolby Vision 片源需要转换才能得到正常观感，否则会发灰发绿。
    info 为空时按 tonemap 开关用通用 zscale 链。
    sdr_nits 是假定的 SDR 显示器白点亮度（尼特），越大成片越暗（默认 100）；
    HDR10 开启映射时按 hdr_method 走 MPC VR 兼容链（元数据 Spline / 固定值 Hable），其他类型走原 zscale/libplacebo 链。

    canvas 用于统一分辨率：先把黑边裁掉（crop），再等比放大到
    canvas，keep_bars=True 时补黑边、False 时填满并裁掉多出的边。
    这样 1080p 版和 4K 版输出同一尺寸，内容区域位置一致，可以直接
    逐像素对比。

    顺序很关键：**先 tonemap 再缩放**。色调映射要在线性光域做，
    缩放也要在线性光域做才不出暗边；两条链的 format 都转成 rgb24，
    所以把 tonemap 链接在 content_filter 前面，中间不落回 yuv。

    SDR 片源按 `info.matrix` 指定解码矩阵；HDR 的映射链自己已经落到
    bt709，不再重复指定，否则会拿错矩阵二次转换。

    PNG 用压缩级别 3：比默认 6 快一倍，体积只大 5%。4K 截图里省下的
    CPU 时间比省下的磁盘空间值钱。
    """
    if tonemap and _use_mpc_export(info, TONEMAP_ALWAYS):
        mpc_ok, _mpc_err = _save_png_mpc(path, t, out, info, canvas, crop,
                                         keep_bars, sdr_nits, hdr_method)
        if mpc_ok:
            return True
    parts: list[str] = []
    if tonemap:
        parts.append(hdr_filter(info, sdr_nits) or hdr_tonemap_chain(sdr_nits))
    if canvas is not None:
        matrix = None
        if not tonemap and info is not None:
            matrix = info.matrix
        depth = info.bit_depth if info is not None else 8
        full = bool(info is not None and info.is_full_range)
        parts.append(content_filter(crop, canvas[0], canvas[1], keep_bars,
                                    matrix=matrix, depth=depth,
                                    full_range=full))
    parts.append("format=rgb24")
    vf = ",".join(parts)
    cmd = [
        ffmpeg(), "-hide_banner", "-nostdin", "-v", "error",
        "-ss", "%.3f" % max(0.0, t), "-i", path, "-frames:v", "1",
        "-an", "-sn", "-vf", vf, "-compression_level", "3", "-y", out,
    ]
    _run(cmd, capture_output=True)
    return os.path.isfile(out) and os.path.getsize(out) > 0
