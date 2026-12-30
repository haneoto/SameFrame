"""主流程：A + C 组合。

C = 纯时间点直取：音频对齐确认偏移为 0 时，直接按同一时刻取帧。
A = 窗口搜索：每个点在各版本里以预测时刻为中心开一个小窗，
    逐帧比对，取最像的那一帧。

两者不是二选一，而是串成一条流水线：
先用音频对齐把各版本的偏移标定出来（几秒），
再对每个点在该版本「预测时刻 ± 半径」的小窗内搜索。
偏移为 0 时窗口搜索自然退化成直取，所以不需要分支判断。

定位与导出两段可并发（`workers` > 1 时同时开多个 ffmpeg），
音频对齐与找切点仍然串行。
"""

from __future__ import annotations

import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import audioalign, ffmpeg as ff, matchcore as mc, naming

SCAN_W, SCAN_H = 240, 136       # 比对用画布
DEFAULT_WORKERS = min(4, max(2, (os.cpu_count() or 4) // 3))  # 并发数
CUT_WINDOW = 5.0                # 在基准版找切点的窗口半径
SEARCH_RADIUS = 0.5             # 各版本搜索半径（±0.5 秒足够覆盖复制帧与帧率差）
FALLBACK_RADIUS = 8.0           # 音频对齐不可信时，改用这么大的搜索半径
POINT_MARGIN = 20.0             # 距离片头片尾至少这么远
MIN_GAP = 8.0                   # 两个取点之间至少隔这么远
ALIGN_SECONDS = 0.0             # 兜底整轨对齐时取多少秒；0 = 整轨


class Cancelled(Exception):
    """用户取消。进度回调里抛出，一路退到调用方。"""


@dataclass
class Version:
    path: str
    info: ff.VideoInfo | None = None
    offset: float = 0.0
    offset_ok: bool = False
    offset_detail: str = ""
    crop: ff.Crop | None = None      # 有效画面区域，统一画布时才探测
    crop_tried: bool = False
    label: str = ""                  # 导出文件名里的命名标识（空=用文件名）

    @property
    def name(self) -> str:
        return os.path.splitext(os.path.basename(self.path))[0]

    @property
    def export_label(self) -> str:
        """命名标识：用户填的优先，没填就用视频文件名。"""
        return self.label or self.name


@dataclass
class Hit:
    version: Version
    pts: float = 0.0
    score: float = 0.0
    jump: float = 0.0
    lead: int = 0                    # 比该版本自己的镜头首帧晚了几帧
    found: bool = False
    cleaned: bool = False
    png: str = ""

    @property
    def status(self) -> str:
        if not self.found:
            return "未找到"
        if self.score >= mc.SAME_FRAME:
            return "同一帧"
        if self.score >= mc.LOOSE_FRAME:
            return "疑似同帧"
        return "可能不同帧"

    @property
    def note(self) -> str:
        if not self.found:
            return ""
        parts = []
        if self.cleaned:
            parts.append("已去叠加层")
        if self.lead:
            parts.append("镜头内第 %d 帧" % (self.lead + 1))
        return "，".join(parts)


@dataclass
class Point:
    index: int
    ref_pts: float = 0.0
    cut: float = 0.0                 # 基准版该切点的跳变强度
    hits: list[Hit] = field(default_factory=list)

    @property
    def all_found(self) -> bool:
        return bool(self.hits) and all(h.found for h in self.hits)

    @property
    def worst(self) -> float:
        found = [h.score for h in self.hits if h.found]
        return min(found) if found else 0.0


@dataclass
class Cut:
    pts: float
    jump: float


def pick_reference(versions: list[Version]) -> int:
    """选基准版。

    排序依据，从重到轻：
    1. 不能是 Dolby Vision（尤其 Profile 5）——没有兼容层，普通解码颜色是错的；
    2. 不能是全范围（pc）——按有限范围解码会整体发灰；
    3. 优先 SDR、bt709，观感最中性；
    4. 优先 25fps——50fps 版约 26% 时长是 2:1 复制帧，做基准没有额外信息量且最慢。
    """
    def rank(v: Version) -> tuple:
        info = v.info
        return (
            1 if info.is_dovi else 0,
            1 if info.is_full_range else 0,
            1 if info.is_hdr else 0,
            0 if info.is_bt709 else 1,
            0 if info.pix_fmt in ("yuv420p", "yuvj420p") else 1,
            abs((info.fps or 25.0) - 25.0),
        )
    return min(range(len(versions)), key=lambda i: rank(versions[i]))


def _log(msg: str, progress=None, pct: float | None = None):
    if progress:
        progress(msg, pct)


class _Ticker:
    """多线程下把进度回调串行化，并按完成数推进百分比。

    progress 回调最终会碰 Qt 控件，必须一次只有一个线程在调它，
    否则日志会串行错乱、进度条数值也会跳。锁只包住回调本身，
    真正的解码/比对在锁外并行跑。
    """

    def __init__(self, progress, total: int, lo: float, hi: float):
        self._progress = progress
        self._total = max(1, total)
        self._lo = lo
        self._hi = hi
        self._done = 0
        self._lock = threading.Lock()

    def tick(self, msg: str) -> None:
        with self._lock:
            self._done += 1
            done = self._done
            if self._progress:
                pct = self._lo + (self._hi - self._lo) * done / self._total
                self._progress(msg, pct)


def _frame_text(pts: float, fps: float) -> str:
    """日志里的落点写法：`第 20377 帧`。

    日志里报帧号而不是秒数，是因为导出目录名和文件名用的都是帧号
    （`point-01_20377,25`），报同一个数才好对照着找。
    """
    return "第 %d 帧" % frame_of(pts, fps)


def align_versions(versions: list[Version], ref_index: int, progress=None) -> None:
    """音频对齐。基准版自身偏移为 0。

    分两步，正常情况只走第一步：

    1. **窗口投票**：在基准版按片长比例取 3 个 60 秒窗口，
       每个窗口到目标版里搜 ±20 秒。偏移是常数，几个独立窗口
       只要一致就可信。3 个窗口约 6 次 seek，4 GB 文件上不到 1 秒。

    2. **整轨兜底**：只有窗口全部对不上（跨 release 片头差超出 ±20 秒、
       或片子太短）才退回整轨互相关。这一步要把整个文件读一遍——
       4 GB 的 4K 文件冷缓存下要 70 秒，是之前「卡住不动」的原因，
       所以只在必要时走。
    """
    ref = versions[ref_index]
    ref.offset, ref.offset_ok, ref.offset_detail = 0.0, True, "基准版"

    others = [i for i in range(len(versions)) if i != ref_index]
    if not others:
        return

    duration = ref.info.duration if ref.info else 0.0
    spans = audioalign.window_spans(duration)
    if not spans:
        # 片子太短，窗口放不下，直接整轨（短片子整轨本来也快）
        _log("片子较短，改用整轨对齐…", progress, 0.02)
        ref_env = audioalign.envelope(
            ff.audio_mono(ref.path, limit=ALIGN_SECONDS))
        for n, i in enumerate(others):
            v = versions[i]
            base = 0.05 + 0.10 * n / max(1, len(others))
            _log("对齐音频 %d/%d：%s" % (n + 1, len(others), v.name),
                 progress, base)
            env = audioalign.envelope(
                ff.audio_mono(v.path, limit=ALIGN_SECONDS))
            off = audioalign.estimate(ref_env, env)
            v.offset, v.offset_ok, v.offset_detail = (
                off.seconds, off.ok, "整轨：" + off.detail)
        return

    ref_envs = []
    for n, start in enumerate(spans):
        _log("读取基准版音频 %d/%d…" % (n + 1, len(spans)),
             progress, 0.02 + 0.02 * n / len(spans))
        ref_envs.append(audioalign.envelope(
            ff.audio_window(ref.path, start, audioalign.WIN_LEN)))

    for n, i in enumerate(others):
        v = versions[i]
        base = 0.02 + 0.10 * n / max(1, len(others))
        _log("对齐音频 %d/%d：%s" % (n + 1, len(others), v.name), progress, base)
        off = _align_one(v, ref, ref_envs, spans, progress, base)
        v.offset = off.seconds
        v.offset_ok = off.ok
        v.offset_detail = off.detail


def _align_one(v: Version, ref: Version, ref_envs: list, spans: list[float],
               progress=None, base: float = 0.0) -> "audioalign.Offset":
    """给一个版本算偏移：先窗口投票，不行再整轨兜底。"""
    votes = []
    pad = audioalign.WIN_SEARCH
    for n, (ref_env, start) in enumerate(zip(ref_envs, spans)):
        _log("比对窗口 %d/%d：%s" % (n + 1, len(spans), v.name),
             progress, base + 0.02 * n / max(1, len(spans)))
        # 目标版多取两头各 pad 秒，正负偏移都有完整数据可对
        lead = min(pad, start)
        env = audioalign.envelope(
            ff.audio_window(v.path, start - lead,
                            audioalign.WIN_LEN + pad + lead))
        votes.append(audioalign.match_window(ref_env, env, lead=lead))

    off = audioalign.combine(votes)
    if off.ok:
        return off

    # 窗口没对上：退回整轨。慢，但能覆盖任意大的片头差。
    _log("窗口对不上，改为整轨对齐：%s" % v.name, progress, base + 0.05)
    ref_full = audioalign.envelope(ff.audio_mono(ref.path, limit=ALIGN_SECONDS))
    env_full = audioalign.envelope(ff.audio_mono(v.path, limit=ALIGN_SECONDS))
    full = audioalign.estimate(ref_full, env_full)
    if full.ok:
        return audioalign.Offset(full.seconds, full.confidence, True,
                                 "整轨：" + full.detail)
    return audioalign.Offset(0.0, 0.0, False,
                             "窗口和整轨都没对上（%s）" % off.detail)


def find_cuts(ref: Version, count: int, seed: int | None = None,
              progress=None, times: list[float] | None = None) -> list[Cut]:
    """在基准版上挑点，每个点吸附到附近最强切点。

    只在切点上取帧，才能保证「截到的是同一帧内容」——
    镜头内部任意一帧没有可辨识的时间定位，两版很容易错开半秒。

    times 非空时按用户给的时间点各自吸附，不再随机挑；
    否则随机挑 count 个，间距小于 MIN_GAP 的丢掉重来。
    """
    cuts: list[Cut] = []
    ref_fps = ref.info.fps if ref.info else 0.0

    if times:
        for i, t in enumerate(times):
            _log("定位手动点 %d/%d（%s附近）…"
                 % (i + 1, len(times), _frame_text(t, ref_fps)),
                 progress, 0.15 + 0.10 * i / max(1, len(times)))
            got = _cut_around(ref, t, CUT_WINDOW, progress)
            if got is None:
                _log("  ✗ %s附近找不到切点，跳过" % _frame_text(t, ref_fps))
                continue
            if any(abs(got.pts - c.pts) < MIN_GAP for c in cuts):
                _log("  · %s与已有点太近，跳过" % _frame_text(t, ref_fps))
                continue
            cuts.append(got)
            _log("  → 第 %s（画面变化 %.1f）"
                 % (_frame_text(got.pts, ref_fps), got.jump))
        cuts.sort(key=lambda c: c.pts)
        return cuts

    rng = random.Random(seed)
    lo = POINT_MARGIN
    hi = max(lo + 1.0, ref.info.duration - POINT_MARGIN)
    tries = 0
    limit = count * 12

    while len(cuts) < count and tries < limit:
        tries += 1
        t = rng.uniform(lo, hi)
        _log("寻找镜头切换处 %d/%d（%s附近）…"
             % (len(cuts) + 1, count, _frame_text(t, ref_fps)),
             progress, 0.15 + 0.10 * len(cuts) / max(1, count))
        got = _cut_around(ref, t, CUT_WINDOW, progress)
        if got is None:
            continue
        if any(abs(got.pts - c.pts) < MIN_GAP for c in cuts):
            continue
        cuts.append(got)
        _log("  → 第 %s（画面变化 %.1f）"
             % (_frame_text(got.pts, ref_fps), got.jump))

    cuts.sort(key=lambda c: c.pts)
    return cuts


def _cut_around(ref: Version, t: float, half: float, progress=None) -> Cut | None:
    """在 t±half 里找最强切点。找不到返回 None。"""
    t = min(max(t, 0.0), max(0.0, (ref.info.duration or t) - 0.05))
    frames, pts = ff.window_frames(ref.path, t - half, 2 * half,
                                   SCAN_W, SCAN_H, ref.info)
    if len(frames) < 4:
        return None
    scores = mc.jump_scores(frames)
    k, value = mc.strongest_cut(scores)
    if k is None or k >= len(pts):
        return None
    return Cut(float(pts[k]), value)


def _match_in(v: Version, cut: Cut, radius: float,
              ref_frame: np.ndarray, get_clean) -> Hit:
    """在 v 里搜与 ref_frame 对应的那一帧。

    get_clean 是惰性取「基准版干净帧」的回调，只在需要兜底时才调用。
    """
    hit = Hit(version=v)
    predicted = cut.pts + v.offset
    # 音频对齐不可信时，偏移本身可能就是错的，把窗口放宽到 ±FALLBACK_RADIUS
    # 靠画面自己找。代价是每个点多解几秒视频，但总比整片「未找到」强。
    use_radius = radius if v.offset_ok else max(radius, FALLBACK_RADIUS)
    frames, pts = ff.window_frames(v.path, predicted - use_radius,
                                   2 * use_radius, SCAN_W, SCAN_H, v.info)
    if len(frames) < 2:
        return hit

    scores = mc.jump_scores(frames)
    k, score, jump, lead = mc.best_first_frame(frames, ref_frame, scores)
    if k is None:
        return hit
    hit.pts, hit.score, hit.jump, hit.lead = float(pts[k]), score, jump, lead
    hit.found = score >= mc.LOOSE_FRAME

    # 分数不够：减掉恒定叠加层（台标、硬字幕）再试。
    # 两边的中位图必须从**等长**窗口里算，残差才能对齐。
    if not hit.found:
        med = mc.median_image(frames)
        if med is not None:
            ref_clean = get_clean(use_radius)
            if ref_clean is not None:
                clean = mc.subtract_median(frames, med)
                k2, score2, jump2, lead2 = mc.best_first_frame(
                    clean, ref_clean, mc.jump_scores(clean))
                if k2 is not None and score2 > hit.score:
                    hit.pts = float(pts[k2])
                    hit.score = score2
                    hit.jump = jump2
                    hit.lead = lead2
                    hit.cleaned = True
                    hit.found = score2 >= mc.LOOSE_FRAME
    return hit


def _clean_ref_frame(ref: Version, pts: float, radius: float):
    """基准版在 pts 处的「干净帧」：同跨度窗口减掉中位图后取最近的那帧。

    必须和对比版用**相同跨度**的窗口，两边中位图才可比。
    """
    frames, times = ff.window_frames(ref.path, pts - radius, 2 * radius,
                                     SCAN_W, SCAN_H, ref.info)
    if len(frames) < 8:
        return None
    med = mc.median_image(frames)
    if med is None:
        return None
    k = int(np.argmin(np.abs(times - pts)))
    return mc.subtract_median(frames, med)[k]


def locate_all(versions: list[Version], ref_index: int, cuts: list[Cut],
               radius: float = SEARCH_RADIUS, progress=None,
               workers: int = 1) -> list[Point]:
    """对每个切点，在各版本里搜索对应帧。

    workers > 1 时各版本并行比对。每个任务是一次独立的 ffmpeg 进程，
    彼此不共享状态，所以并发的只是「开窗口解码 + 算 NCC」这一段。
    基准帧和干净帧都在主线程先算好再传进去，避免重复解码同一段。
    """
    ref = versions[ref_index]
    ref_fps = ref.info.fps if ref.info else 0.0
    points: list[Point] = []
    total = max(1, len(cuts) * len(versions))
    ticker = _Ticker(progress, total, 0.35, 0.90)
    workers = max(1, int(workers))

    for pi, cut in enumerate(cuts):
        point = Point(index=pi + 1, ref_pts=cut.pts, cut=cut.jump)

        # 基准帧与各版本走同一个取帧函数，避免两边时间基准差一帧
        ref_got = ff.frame_at_in_window(ref.path, cut.pts, radius,
                                        SCAN_W, SCAN_H, ref.info)
        ref_frame = ref_got[0] if ref_got else None
        # 干净帧只在真的需要兜底时才算（要多开一个窗口，不便宜）。
        # 缓存按窗口半径分开存：中位图必须和对比版用同一跨度才可比。
        lazy_clean: dict[float, object] = {}
        clean_lock = threading.Lock()

        def get_clean(span: float):
            # 注意：干净帧是 numpy 数组，不能用 `or` 兜底（数组没有真值）
            key = round(float(span), 3)
            with clean_lock:
                if key in lazy_clean:
                    cached = lazy_clean[key]
                    return None if cached is False else cached
            got = _clean_ref_frame(ref, cut.pts, span)
            with clean_lock:
                lazy_clean[key] = got if got is not None else False
            return got

        def match_one(vi: int, v: Version) -> Hit:
            if vi == ref_index:
                return Hit(version=v, found=ref_frame is not None,
                           pts=ref_got[1] if ref_got else 0.0, score=1.0,
                           jump=cut.jump)
            if ref_frame is None:
                return Hit(version=v)
            return _match_in(v, cut, radius, ref_frame, get_clean)

        def report(vi: int, v: Version) -> None:
            ticker.tick("比对 %d/%d 版 @ %s"
                        % (vi + 1, len(versions), _frame_text(cut.pts, ref_fps)))

        if workers > 1 and len(versions) > 1:
            with ThreadPoolExecutor(max_workers=workers,
                                    thread_name_prefix="locate") as pool:
                futures = []
                for vi, v in enumerate(versions):
                    futures.append((vi, v, pool.submit(match_one, vi, v)))
                hits: list[Hit] = []
                for vi, v, fut in futures:
                    hits.append(fut.result())
                    report(vi, v)
        else:
            hits = []
            for vi, v in enumerate(versions):
                hits.append(match_one(vi, v))
                report(vi, v)

        point.hits.extend(hits)
        points.append(point)
    return points


def _probe_crop(v: Version, attempts: int = 5) -> ff.Crop | None:
    """在一个版本上试几个时间点探测黑边。探测不到（或没有真黑边）返回 None。

    只认 letterbox/pillarbox 那种整条的黑边：一条边厚度不到
    `ff.min_bar()`（约 0.5% 或 8 像素）就当作没有，避免几像素的编码残留
    被裁掉后，各版本画面反而对不齐。
    """
    if v.info is None:
        return None
    # 多试几个点：全黑、全亮、纯色镜头扫不出边界，会被 detect_crop 判成 None。
    return ff.probe_crop(v.info, attempts=attempts)


def detect_crops(versions: list[Version], ref_index: int = 0,
                 progress=None) -> None:
    """探测各版本的有效画面区域（去黑边），供「裁黑边」模式用。

    基准版先探测（多试几个点），其余版本探测失败时，按基准版的宽高比
    从画面中央推出一个等效裁切区域。同一集各版本的画面内容是一样的，
    宽高比相同，所以这个兜底比「整帧缩放」靠谱得多——整帧缩放会把
    黑边一起缩进去，画布和其他版本对不上。

    4K 片源每个点约 0.4~1.2 秒，版本多时这里会占十几秒，所以只在
    用户勾了「统一画布」时才调用。
    """
    order = [ref_index] + [i for i in range(len(versions)) if i != ref_index]
    ref_crop: ff.Crop | None = None

    for step, i in enumerate(order):
        v = versions[i]
        if v.crop_tried:
            if i == ref_index:
                ref_crop = v.crop
            continue
        v.crop_tried = True
        _log("探测画幅 %d/%d（%s）…" % (step + 1, len(order), v.name),
             progress, 0.88 + 0.01 * step / max(1, len(order)))

        got = _probe_crop(v, attempts=10 if i == ref_index else 5)
        if got is not None:
            v.crop = got
            _log("  → 有效画面 %dx%d（左 %d，上 %d，宽高比 %.3f）"
                 % (got.width, got.height, got.left, got.top, got.ratio))
        elif ref_crop is not None and v.info and v.info.width and v.info.height:
            # 兜底：按基准版宽高比从中央裁
            height = int(round(v.info.width / ref_crop.ratio))
            height -= height % 2
            height = min(height, v.info.height)
            top = (v.info.height - height) // 2
            v.crop = ff.Crop(width=v.info.width, height=height, left=0, top=top)
            _log("  · 探测不到黑边，按基准版宽高比 %.3f 居中裁成 %dx%d"
                 % (ref_crop.ratio, v.info.width, height))
        else:
            _log("  · 探测不到黑边，按原画面处理")

        if i == ref_index:
            ref_crop = v.crop


def frame_of(pts: float, fps: float) -> int:
    """把秒换算成帧号（四舍五入）。fps 未知时按 25 算。"""
    rate = fps if fps and fps > 0 else 25.0
    return int(round(max(0.0, pts) * rate))


def point_folder(index: int, ref_pts: float, fps: float) -> str:
    """取点文件夹名：`point-01_22691,25`（帧号,帧率）。"""
    return "%s_%d,%s" % (naming.point_prefix(index), frame_of(ref_pts, fps),
                         naming.format_fps(fps))


def export(versions: list[Version], points: list[Point], out_dir: str,
           tonemap: bool = True, progress=None,
           canvas: tuple[int, int] | None = None,
           keep_bars: bool = True, ref_fps: float = 0.0,
           subfolders: bool = True, workers: int = 1,
           sdr_nits=ff.SDR_NITS_DEFAULT,
           hdr_method=ff.HDR_METHOD_METADATA) -> list[str]:
    """导出每个点的每个版本。

    canvas 非空时统一到这个分辨率：先裁掉各版本自己的黑边，再等比
    放大到 canvas，keep_bars 决定是补黑边还是填满裁边。

    文件名和文件夹名都用「帧号,帧率」而不是秒数，与模式B 的命名一致，
    也方便按帧号回查：`point-01_22691,25/版本名_22691,25.png`。
    文件夹名用**基准版**的帧率，因为 point.ref_pts 是基准版时间轴上的
    时刻；每个文件的帧号则按该版本自己的帧率换算。

    subfolders=False 时不建 `point-*` 子文件夹，全部图平铺在 out_dir 里，
    文件名前面加 `point-01_` 前缀代替文件夹分组。

    workers > 1 时多个版本的 PNG 并行导出。导出是纯 CPU 的缩放+
    色调映射，4K 单张 1–2 秒，并行收益明显。
    """
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []
    total = max(1, sum(len(p.hits) for p in points))
    ticker = _Ticker(progress, total, 0.90, 0.99)
    workers = max(1, int(workers))

    # 先把任务和目录都准备好，线程里只做写文件，不碰文件系统结构
    tasks: list[tuple[Point, Hit, str]] = []
    for point in points:
        if subfolders:
            folder = os.path.join(out_dir, point_folder(point.index,
                                                        point.ref_pts, ref_fps))
            os.makedirs(folder, exist_ok=True)
        else:
            folder = out_dir
        for hit in point.hits:
            if not hit.found:
                continue
            fps = hit.version.info.fps if hit.version.info else 0.0
            label = naming.sanitize_field(hit.version.export_label) or "unnamed"
            frame = frame_of(hit.pts, fps)
            name = naming.export_filename(point.index, frame,
                                          naming.format_fps(fps), label,
                                          subfolders=subfolders)
            tasks.append((point, hit, os.path.join(folder, name)))

    def write_one(task) -> str | None:
        _, hit, path = task
        use_tm = tonemap and hit.version.info.is_hdr
        # 「补黑边（模拟截屏）」保留整帧原样：不裁源黑边，只按比例缩放后补边。
        crop = hit.version.crop if not keep_bars else None
        ok = ff.save_png(hit.version.path, hit.pts, path, tonemap=use_tm,
                         info=hit.version.info, canvas=canvas,
                         crop=crop, keep_bars=keep_bars,
                         sdr_nits=sdr_nits, hdr_method=hdr_method)
        if ok:
            hit.png = path
            return path
        return None

    def report(task) -> None:
        _, hit, _ = task
        fps = hit.version.info.fps if hit.version.info else 0.0
        ticker.tick("导出 %s @ %s"
                    % (hit.version.name, _frame_text(hit.pts, fps)))

    if workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="export") as pool:
            futures = [(t, pool.submit(write_one, t)) for t in tasks]
            for task, fut in futures:
                path = fut.result()
                if path:
                    written.append(path)
                report(task)
    else:
        for task in tasks:
            path = write_one(task)
            if path:
                written.append(path)
            report(task)

    return written


def run(paths: list[str], count: int = 5, out_dir: str = "output",
        radius: float = SEARCH_RADIUS, seed: int | None = None,
        ref_index: int | None = None, tonemap: bool = True,
        do_export: bool = True, manual_times: list[float] | None = None,
        on_versions=None,
        canvas: tuple[int, int] | None = None, keep_bars: bool = True,
        labels: dict[str, str] | None = None,
        subfolders: bool = True, workers: int = 1,
        sdr_nits=ff.SDR_NITS_DEFAULT,
        hdr_method=ff.HDR_METHOD_METADATA,
        progress=None) -> dict:
    """完整流程。返回结果摘要。

    do_export=False 时只定位不导图，用来快速试跑（导出占全程一半时间）。
    manual_times 非空时按用户给的时间点取点，不再随机挑。
    on_versions 在探测完各版本后回调一次，界面可以先把表格填上。
    canvas 非空时统一导出尺寸（模拟 4K 截屏），keep_bars 决定是否补黑边。
    labels 是 {路径: 命名标识}，导出文件名里用它，没给就用视频文件名。
    subfolders=False 时不建 `point-*` 子文件夹，图全部平铺在 out_dir 里。
    workers 是并发数：同时比对/导出几个版本。串行是 1。
    """
    if not paths:
        raise ValueError("至少要一个视频文件")

    labels = dict(labels or {})
    _log("读取视频信息…", progress, 0.0)
    versions = [Version(path=p, label=labels.get(p, "")) for p in paths]
    for v in versions:
        v.info = ff.probe(v.path)

    if ref_index is None:
        ref_index = pick_reference(versions)
    ref = versions[ref_index]
    _log("基准版：%s" % ref.name, progress, 0.01)
    if on_versions is not None:
        on_versions(versions, ref_index)

    align_versions(versions, ref_index, progress)

    cuts = find_cuts(ref, count, seed=seed, progress=progress,
                     times=manual_times)
    if not cuts:
        raise RuntimeError("在基准版里找不到可用的切点")

    points = locate_all(versions, ref_index, cuts, radius=radius,
                        progress=progress, workers=workers)

    if not points:
        raise RuntimeError("在基准版里找到的切点，没有任何一个能在各版本对上")

    written: list[str] = []
    if do_export:
        if canvas is not None and not keep_bars:
            detect_crops(versions, ref_index, progress)
        written = export(versions, points, out_dir, tonemap=tonemap,
                         progress=progress, canvas=canvas,
                         keep_bars=keep_bars, ref_fps=ref.info.fps,
                         subfolders=subfolders, workers=workers,
                         sdr_nits=sdr_nits, hdr_method=hdr_method)

    return {
        "reference": ref,
        "versions": versions,
        "ref_index": ref_index,
        "points": points,
        "files": written,
        "out_dir": out_dir,
        "canvas": canvas,
        "keep_bars": keep_bars,
        "subfolders": subfolders,
    }
