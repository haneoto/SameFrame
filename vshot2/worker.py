"""模式A 的后台线程。

流水线本身是纯函数式的（pipeline.run），这里只负责：
1. 把它的 progress 回调转成 Qt 信号；
2. 取消：进度回调里检查标志，一旦为真就抛 Cancelled，一路退出来。

音频对齐和找切点串行；定位、导出两段按 workers 并发。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from PySide6.QtCore import QThread, Signal

from . import ffmpeg as ff, naming, pipeline


@dataclass
class VersionSummary:
    """版本表里一行的内容。"""

    path: str
    duration: float = 0.0
    start_time: float = 0.0
    fps: float = 0.0
    geometry: str = ""
    error: str = ""
    is_ref: bool = False

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


def _geometry(info: ff.VideoInfo) -> str:
    if not (info.width and info.height):
        return "—"
    return "%dx%d" % (info.width, info.height)


class ModeAWorker(QThread):
    phase = Signal(str)                  # 当前阶段，显示在状态栏
    log = Signal(str)                    # 一行日志
    progress = Signal(int, int, str)     # 已完成, 总数, 当前动作
    analysis_done = Signal(object)       # list[VersionSummary]
    points_ready = Signal(object)        # list[pipeline.Point]
    finished_with = Signal(object)       # 结果字典 | None

    def __init__(self, paths, count=5, seed=None, analyze_only=False,
                 output_root="", tonemap=True, manual_times=None,
                 ref_index=None, radius=0.5, canvas=None, keep_bars=True,
                 labels=None, subfolders=True, workers=1,
                 sdr_nits=ff.SDR_NITS_DEFAULT,
                 hdr_method=ff.HDR_METHOD_METADATA, parent=None):
        super().__init__(parent)
        self._paths = list(paths)
        self._count = max(1, int(count))
        self._seed = seed
        self._analyze_only = bool(analyze_only)
        self._output_root = output_root
        self._tonemap = bool(tonemap)
        self._manual_times = list(manual_times or [])
        self._ref_index = ref_index
        self._radius = float(radius)
        self._canvas = canvas
        self._keep_bars = bool(keep_bars)
        self._labels = dict(labels or {})
        self._subfolders = bool(subfolders)
        self._workers = max(1, int(workers))
        self._sdr_nits = ff.normalize_sdr_nits(sdr_nits)
        self._hdr_method = ff.normalize_hdr_method(hdr_method)
        self._stop = False

    # ---------------------------------------------------------------- 控制
    def cancel(self) -> None:
        self._stop = True

    # ---------------------------------------------------------------- 主流程
    def _progress(self, msg: str, pct: float | None) -> None:
        if self._stop:
            raise pipeline.Cancelled()
        self.log.emit(msg)
        self.phase.emit(msg)
        if pct is not None:
            self.progress.emit(int(round(pct * 100)), 100, msg)
        else:
            self.progress.emit(-1, 0, msg)

    def _on_versions(self, versions, ref_index: int) -> None:
        summaries = []
        for i, v in enumerate(versions):
            info = v.info
            if info is None:
                summaries.append(VersionSummary(path=v.path, error="读取失败"))
                continue
            summaries.append(VersionSummary(
                path=v.path, duration=info.duration,
                start_time=info.start_time, fps=info.fps,
                geometry=_geometry(info), is_ref=(i == ref_index)))
        self.analysis_done.emit(summaries)

    def run(self) -> None:
        try:
            result = pipeline.run(
                self._paths,
                count=self._count,
                out_dir=self._output_root or "output",
                radius=self._radius,
                seed=self._seed,
                ref_index=self._ref_index,
                tonemap=self._tonemap,
                do_export=not self._analyze_only,
                manual_times=self._manual_times,
                on_versions=self._on_versions,
                canvas=self._canvas,
                keep_bars=self._keep_bars,
                labels=self._labels,
                subfolders=self._subfolders,
                workers=self._workers,
                sdr_nits=self._sdr_nits,
                hdr_method=self._hdr_method,
                progress=self._progress,
            )
        except pipeline.Cancelled:
            self.log.emit("已取消")
            self.finished_with.emit(None)
        except Exception as exc:            # noqa: BLE001 - 界面要显示任何失败
            self.log.emit("✗ 流程中断：%s" % exc)
            self.finished_with.emit(None)
        else:
            self.points_ready.emit(result["points"])
            self.finished_with.emit(result)


def _folder_name(point_index: int, describe: str) -> str:
    safe = "".join("_" if ch in ':/\\*?"<>|' else ch for ch in describe)
    return "点%02d %s" % (point_index, safe.strip())


def _hms(seconds: float, ms: bool = False) -> str:
    """秒数转成 `时:分:秒`。

    ms 为真时秒后带三位毫秒（1:23.456），否则保留一位小数（1:23.5）。
    精确到毫秒的场合用 ms=True，时长这类粗读的地方用默认值就够了。
    """
    if seconds is None or seconds < 0:
        return "—"
    total = float(seconds)
    h = int(total // 3600)
    m = int(total % 3600 // 60)
    s = total % 60
    if ms:
        whole = int(s)
        frac = int(round((s - whole) * 1000))
        if frac >= 1000:      # 四舍五入进位
            whole += 1
            frac -= 1000
        if whole >= 60:
            whole -= 60
            m += 1
        if m >= 60:
            m -= 60
            h += 1
        if h:
            return "%d:%02d:%02d.%03d" % (h, m, whole, frac)
        return "%d:%02d.%03d" % (m, whole, frac)
    if h:
        return "%d:%02d:%04.1f" % (h, m, s)
    return "%d:%04.1f" % (m, s)


def _frame_label(pts: float, fps: float) -> str:
    """`帧号,帧率`，与导出的文件名写法一致。"""
    return "%d,%s" % (pipeline.frame_of(pts, fps), naming.format_fps(fps))


def info_texts(info) -> dict:
    """把 VideoInfo 转成版本表里那几列要显示的文字。

    拖进文件就先 ffprobe 一次，用这个函数填表，不用等整轮分析。
    info 为 None 表示还没探测到；探测失败传 error 字符串。
    """
    if info is None:
        return {"state": "…", "fps": "…", "duration": "…",
                "start": "…", "geometry": "…"}
    return {
        "state": "可用",
        "fps": ("%g" % info.fps) if info.fps else "—",
        "duration": _hms(info.duration),
        "start": "%.3fs" % info.start_time,
        "geometry": info.resolution,
    }


def error_texts(message: str = "") -> dict:
    """探测失败时那几列显示的文字（错误原因放悬停提示里）。"""
    return {"state": "不可用", "fps": "—", "duration": "—",
            "start": "—", "geometry": "—", "error": message}
