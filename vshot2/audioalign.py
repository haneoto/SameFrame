"""音频对齐：确定各版本之间的时间偏移。

原理：同一集的不同版本，音频内容相同（可能编码不同、声道不同），
只是起点可能有偏移。把音频降采样成 8kHz 单声道，按 50ms 一格算能量包络，
再做互相关找偏移。

分两级：

1. **全局粗对齐**：对整条包络做 FFT 互相关，一次就能覆盖任意大的片头差
   （实测某剧两版片头差 114.6 秒，整集 FFT 只要 0.02 秒）。
   峰/中位数比值 >20 说明峰非常明确，可信。

2. **分段精修**：以粗偏移为中心，把片子切成 8 段，每段在 ±SEARCH 格内
   做局部 NCC，取中位数。这一步能剔除个别被静音/配乐段落带偏的结果，
   并把精度收敛到 50ms 量级。

为什么不能只用分段：分段每段只在 ±30 秒内搜，跨 release 的片头差
经常超过这个范围，于是永远搜不到（实测全部段落得分 0.12~0.29）。
为什么不能只用全局：整集包络整体起伏平缓，局部细节被平均掉，
遇到静音段落多的片子峰可能不唯一。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SR = 8000
HOP = 0.05          # 50ms 一格
SEARCH = 600        # 每段最多搜 ±30 秒（相对粗偏移）
SEGMENTS = 8        # 把片子切成这么多段分别估
SEG_LEN = 40.0      # 每段取这么长音频
MIN_CONFIDENCE = 0.55
MIN_PEAK_RATIO = 8.0   # 全局互相关峰/中位数，低于此认为不可信


@dataclass
class Offset:
    seconds: float = 0.0
    confidence: float = 0.0
    ok: bool = False
    detail: str = ""

    @property
    def frames(self) -> str:
        return "%+.3f 秒" % self.seconds


def envelope(samples: np.ndarray) -> np.ndarray:
    """按 50ms 分格算 RMS 能量。"""
    if samples.size == 0:
        return np.zeros(0, dtype=np.float32)
    step = int(SR * HOP)
    n = samples.size // step
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    block = samples[: n * step].reshape(n, step)
    return np.sqrt((block.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def _global_offset(ref: np.ndarray, cur: np.ndarray) -> tuple[float, float]:
    """整条包络做 FFT 互相关，返回（偏移格数, 峰/中位数比值）。

    偏移格数为正表示 cur 的内容比 ref **晚**出现。
    用抛物线插值把峰细化到亚格。

    只在整轨兜底时用。窗口路径不走这里：短窗口做全局互相关会
    被包络里的重复结构骗到，实测人为造 60 秒错位，在 ±20 秒里
    搜到的假峰比值仍有 26，看上去和真峰一样可信。
    """
    x = ref.astype(np.float64)
    y = cur.astype(np.float64)
    if x.size < 4 or y.size < 4:
        return 0.0, 0.0
    x -= x.mean()
    y -= y.mean()

    n = 1
    while n < max(x.size, y.size) * 2:
        n *= 2
    cc = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(y, n)), n)

    k = int(np.argmax(cc))
    d = 0.0
    if 0 < k < n - 1:
        y0, y1, y2 = float(cc[k - 1]), float(cc[k]), float(cc[k + 1])
        den = y0 - 2.0 * y1 + y2
        if den != 0.0:
            d = 0.5 * (y0 - y2) / den
    med = float(np.median(np.abs(cc)))
    ratio = float(cc[k] / med) if med > 1e-12 else 0.0
    # cc[k] = Σ x[i]·y[i-k]，峰在 k 表示 cur 的内容比 ref 晚 -k 格
    lag = k + d
    if lag > n / 2:
        lag -= n
    return -lag, ratio


def _search_one(ref: np.ndarray, cur: np.ndarray, ref_start: int, seg: int,
                center: int = 0, search: int = SEARCH) -> tuple[int, float]:
    """在 cur 里搜 ref[ref_start:ref_start+seg] 的最佳对齐格偏移。

    center 是粗估的偏移格数，搜索范围以它为中心展开 ±search。
    返回（cur 里对应 ref_start 的位置 - ref_start, 局部 NCC）。
    """
    lo = max(0, ref_start + center - search)
    hi = min(cur.size, ref_start + seg + center + search)
    if hi - lo < seg:
        return 0, 0.0
    window = cur[lo:hi]
    template = ref[ref_start: ref_start + seg]
    if template.size < seg:
        return 0, 0.0

    # 归一化后模板与窗内每格的内积 = 一个滑动点积，用 FFT 一次算完
    t = template.astype(np.float64)
    t -= t.mean()
    tn = float(np.sqrt((t * t).sum()))
    if tn < 1e-9:
        return 0, 0.0
    w = window.astype(np.float64)
    # 每个长度为 seg 的窗分别去均值，等价于「局部零均值」相关
    csum = np.concatenate(([0.0], np.cumsum(w)))
    csum2 = np.concatenate(([0.0], np.cumsum(w * w)))
    num = np.correlate(w, t, mode="valid")
    segsum = csum[seg:] - csum[:-seg]
    segsum2 = csum2[seg:] - csum2[:-seg]
    var = segsum2 - segsum * segsum / seg
    var = np.maximum(var, 1e-12)
    score = num / (tn * np.sqrt(var))

    best = int(np.argmax(score))
    # 峰贴在可行范围的边界上，说明真正的最佳位置在窗口外（被裁掉了），
    # 这一段不可信——典型场景：cur 的片头比 ref 短，最早几段对不上。
    if best <= 2 or best >= score.size - 3:
        return 0, 0.0
    return (lo + best) - ref_start, float(score[best])


def estimate(ref_env: np.ndarray, cur_env: np.ndarray,
             seg: int = int(SEG_LEN / HOP)) -> Offset:
    """估算 cur 相对 ref 的时间偏移。

    返回值 > 0 表示 cur 的内容比 ref **晚**出现（需要 +offset 才对上）。
    """
    if ref_env.size < seg * 2 or cur_env.size < seg * 2:
        return Offset(0.0, 0.0, False, "音频太短")

    # ---- 第一级：全局粗对齐（覆盖任意大的片头差）
    coarse, ratio = _global_offset(ref_env, cur_env)
    coarse_ok = ratio >= MIN_PEAK_RATIO

    # ---- 第二级：以粗偏移为中心，分段精修
    n = min(ref_env.size, cur_env.size)
    center = int(round(coarse))
    lags: list[int] = []
    scores: list[float] = []
    starts = np.linspace(0, max(0, n - seg), SEGMENTS, dtype=int)
    for s in starts:
        s = int(s)
        lag, score = _search_one(ref_env, cur_env, s, seg, center)
        if score >= MIN_CONFIDENCE:
            lags.append(lag)
            scores.append(score)

    if not lags:
        if coarse_ok:
            return Offset(coarse * HOP, ratio,
                          True, "全局互相关（峰/中位数 %.0f）" % ratio)
        return Offset(0.0, 0.0, False, "各段都找不到可靠对齐")

    arr = np.array(lags, dtype=np.float64)
    med = float(np.median(arr))
    # 只保留与中位数接近的段，剔除个别被静音段落带偏的结果
    keep = np.abs(arr - med) <= 3
    if keep.sum() == 0:
        keep = np.ones_like(arr, dtype=bool)
    final = float(np.median(arr[keep]))
    conf = float(np.mean(np.array(scores)[keep]))

    spread = float(arr[keep].max() - arr[keep].min())
    detail = "%d/%d 段一致，离散 %.0f 格" % (int(keep.sum()), len(lags), spread)
    ok = spread <= 2 and conf >= MIN_CONFIDENCE
    return Offset(final * HOP, conf, ok, detail)


def shift_to_target(src_pts: float, offset: float) -> float:
    """把基准版时间戳换算到目标版时间戳。

    offset 由 estimate(ref, cur) 得到，表示 cur 晚出现多少秒，
    因此目标版同一内容的时刻 = 基准时刻 + offset。
    """
    return src_pts + offset


# ------------------------------------------------- 窗口投票（推荐路径）

WIN_LEN = 60.0          # 每个窗口取这么长音频
WIN_AT = (0.15, 0.5, 0.85)   # 窗口在片长里的相对位置
WIN_SEARCH = 20.0       # 单窗口搜索半径（秒）；跨 release 实测最大差 15 秒
WIN_AGREE = 0.10        # 两个窗口算出的偏移差在这个范围内算一致
WIN_MIN_NCC = 0.45      # 单窗口局部 NCC 下限


def window_spans(duration: float, length: float = WIN_LEN,
                 at: tuple[float, ...] = WIN_AT,
                 pad: float = WIN_SEARCH) -> list[float]:
    """按片长比例算出各窗口的起点。

    返回空列表表示片子太短、放不下带余量的窗口，调用方应改用整轨。
    要求：片长至少容得下「两头各留 pad 余量 + 一个 length」的窗口，
    否则目标版截取时左端会被片头截断，负偏移搜不到。
    """
    if duration <= 0:
        return []
    if duration < length + 2 * pad:
        return []
    spans = []
    for frac in at:
        start = duration * frac - length / 2.0
        start = min(max(start, pad), duration - length - pad)
        spans.append(round(start, 3))
    return spans


def match_window(ref_env: np.ndarray, cur_env: np.ndarray,
                 max_lag: float = WIN_SEARCH, lead: float | None = None) -> Offset:
    """在一个短窗口里估偏移，搜索范围限制在 ±max_lag 秒。

    cur_env 的起点比窗口起点提前了 lead 秒（贴片头时提前量会被截短，
    所以要由调用方传进来）。偏移为 0 时，基准版窗口的第一个格子
    对应 cur_env 的第 lead/HOP 格。

    这里用和整轨路径同一个局部 NCC 搜索（_search_one），
    它直接在 cur 上滑窗，不需要关心正负号约定，也不受
    包络里重复结构在远处的干扰——搜索范围本身就是 ±max_lag。
    """
    seg = min(ref_env.size, int(WIN_LEN / HOP))
    lead_steps = int(round((max_lag if lead is None else lead) / HOP))
    search = int(max_lag / HOP)
    if seg < int(4.0 / HOP) or cur_env.size < seg + lead_steps:
        return Offset(0.0, 0.0, False, "音频太短")
    lag, ncc = _search_one(ref_env, cur_env, 0, seg,
                           center=lead_steps, search=search)
    if ncc < WIN_MIN_NCC:
        return Offset((lag - lead_steps) * HOP, ncc, False,
                      "相似度 %.2f 偏低" % ncc)
    return Offset((lag - lead_steps) * HOP, ncc, True,
                  "相似度 %.2f" % ncc)


def combine(windows: list[Offset], length: float = WIN_LEN) -> Offset:
    """把各窗口的结果投票合并。

    偏移是常数，所以两个独立窗口只要一致就可以采信。
    全部一致取中位数；不一致时只要有一半以上落在同一簇也采信；
    都散开就报不可信，由调用方决定是否退回整轨。
    """
    ok = [w for w in windows if w.ok]
    if not ok:
        return Offset(0.0, 0.0, False, "各窗口都没有可靠结果")
    vals = np.array([w.seconds for w in ok], dtype=np.float64)
    if vals.size == 1:
        # 只有一个窗口可信：片子太短时才会这样，能用但标注清楚
        return Offset(float(vals[0]), ok[0].confidence, True,
                      "仅 1 个窗口（%.0f 秒）" % length)
    med = float(np.median(vals))
    keep = np.abs(vals - med) <= WIN_AGREE
    if keep.sum() < 2:
        return Offset(float(vals[0]), 0.0, False,
                      "%d 个窗口结果不一致（%s）"
                      % (vals.size, "、".join("%+.2f" % v for v in vals)))
    final = float(np.median(vals[keep]))
    spread = float(vals[keep].max() - vals[keep].min())
    conf = float(np.mean([w.confidence for w, k in zip(ok, keep) if k]))
    return Offset(final, conf, True,
                  "%d/%d 个窗口一致，离散 %.2f 秒"
                  % (int(keep.sum()), vals.size, spread))

