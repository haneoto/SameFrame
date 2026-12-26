"""切点检测与帧比对。

两个核心度量：

* `jump` —— 相邻两帧的差异强度，用来找镜头切换。
  用「直方图距离」与「结构距离」加权：直方图对整体明暗变化敏感，
  结构距离（1-NCC）对构图变化敏感，两者互补。
  实测真实硬切在 240x136 灰度上跳变量在 49–70，而原生 50p 段内
  相邻帧差只有 0.3–4.4，分离度极大。

* `ncc` —— 两帧的归一化互相关，用来判定「是不是同一帧」。
  同母版不同码率 ≥0.999；HDR 与 SDR 之间约 0.98–0.99；
  不同帧通常 <0.95。
"""

from __future__ import annotations

import numpy as np

# 判定阈值
SAME_FRAME = 0.97       # 认定为同一帧
LOOSE_FRAME = 0.90      # 疑似同一帧，标注出来
CUT_STRONG = 12.0       # 强硬切
CUT_WEAK = 5.0          # 弱切点下限，低于此值不建议取帧

NEAR_TIE = 0.9995       # NCC 视为「同样好」的区间
SNAP_FRAMES = 8         # 回退到镜头首帧时最多回退这么多帧
FIRST_FRAME_SLACK = 0.002  # 首帧相似度允许比最佳帧低这么多，才改用首帧


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64, copy=False)
    b = b.astype(np.float64, copy=False)
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def _histogram(frame: np.ndarray, bins: int = 32) -> np.ndarray:
    h = np.histogram(frame, bins=bins, range=(0.0, 255.0))[0]
    total = float(h.sum()) or 1.0
    return h / total


def jump_scores(frames: np.ndarray) -> np.ndarray:
    """相邻帧差异，长度 = len(frames) - 1。

    返回值是 0–100 量级，真实硬切通常 >40。
    """
    n = len(frames)
    if n < 2:
        return np.zeros(0, dtype=np.float64)

    small = frames
    # 结构距离：逐对算 NCC，向量化
    flat = small.reshape(n, -1).astype(np.float64)
    flat = flat - flat.mean(axis=1, keepdims=True)
    norm = np.sqrt((flat * flat).sum(axis=1))
    norm[norm < 1e-9] = 1e-9
    unit = flat / norm[:, None]
    pair_ncc = (unit[:-1] * unit[1:]).sum(axis=1)
    struct = np.clip((1.0 - pair_ncc) / 2.0, 0.0, 1.0)

    # 直方图距离
    hists = np.stack([_histogram(f) for f in small])
    hist = np.abs(np.diff(hists, axis=0)).sum(axis=1) / 2.0

    return (0.45 * hist + 0.55 * struct) * 100.0


def strongest_cut(scores: np.ndarray, lo: int = 0, hi: int | None = None):
    """返回窗口内最强切点的**新镜头第一帧下标**。

    切点定义统一为「新镜头第一帧」：若 frames[i-1]→frames[i] 是切点，
    则取 i。返回 (index, score)；没有足够强的切点返回 (None, 0.0)。
    """
    if scores.size == 0:
        return None, 0.0
    hi = scores.size if hi is None else min(hi, scores.size)
    lo = max(0, lo)
    if hi <= lo:
        return None, 0.0
    seg = scores[lo:hi]
    k = int(np.argmax(seg))
    value = float(seg[k])
    if value < CUT_WEAK:
        return None, value
    # 相邻峰几乎同样强时取靠前的，避免落在镜头内部
    j = k
    while j > 0 and seg[j - 1] >= value * 0.98:
        j -= 1
    return lo + j + 1, value


def shot_start(frames: np.ndarray, index: int, limit: int = SNAP_FRAMES) -> int:
    """从 index 往前退，直到退到当前镜头的第一帧。

    匹配到的是「同一帧画面」不代表它就是新镜头第一帧：帧率不同的版本
    可能落在切点后 1–2 帧。这里用相邻帧跳变量往前找边界——跳变小的
    说明还在同一镜头内，继续往前；遇到大跳变就说明上一帧已属旧镜头。
    """
    k = int(index)
    steps = 0
    while k > 0 and steps < limit:
        pair = jump_scores(frames[k - 1:k + 1])
        if pair.size == 0 or float(pair[0]) >= CUT_WEAK:
            break
        k -= 1
        steps += 1
    return k


def cut_into(scores: np.ndarray, index: int) -> float:
    """进入第 index 帧时的那一次跳变。

    scores[i] 是 frames[i] → frames[i+1] 的跳变，所以「进入第 index 帧」
    对应的是 scores[index - 1]。这个差一错误会让裁决偏向镜头内部的帧。
    """
    if scores is None or index <= 0 or index - 1 >= scores.size:
        return 0.0
    return float(scores[index - 1])


def best_in_window(frames: np.ndarray, ref: np.ndarray,
                   scores: np.ndarray | None = None):
    """在窗口里找与 ref 最像的帧。

    返回 (index, ncc, cut_score)。若有多帧几乎同样像（复制帧、
    静止镜头），用切点强度做裁决——优先取切点后那一帧。
    """
    if len(frames) == 0:
        return None, 0.0, 0.0
    sims = np.array([ncc(ref, f) for f in frames])
    top = float(sims.max())
    near = np.flatnonzero(sims >= max(top - 1e-4, NEAR_TIE * top))
    if near.size <= 1:
        k = int(np.argmax(sims))
        return k, float(sims[k]), cut_into(scores, k)

    # 同样像：优先切点后那一帧
    if scores is not None and scores.size:
        ranked = sorted(near.tolist(), key=lambda i: (-cut_into(scores, i), i))
        k = int(ranked[0])
    else:
        k = int(near[0])
    return k, float(sims[k]), cut_into(scores, k)


def best_first_frame(frames: np.ndarray, ref: np.ndarray,
                     scores: np.ndarray | None = None):
    """在窗口里找最像的帧，并优先取该镜头的第一帧。

    两个目标会冲突：各版本的切点位置本身可能差 1–3 帧（重新编码时
    切点落在不同帧上）。这时「自己镜头的第一帧」与「和基准同一帧画面」
    只能选一个。取帧的目的既然是同一帧画面，就以内容为准——只有当
    镜头首帧的相似度**几乎一样好**时才用它。

    返回 (index, ncc, cut_score, lead)，lead 是离自己镜头首帧的帧数。
    """
    k, sim, cut = best_in_window(frames, ref, scores)
    if k is None:
        return None, 0.0, 0.0, 0
    k0 = shot_start(frames, k)
    if k0 != k:
        sim0 = ncc(ref, frames[k0])
        if sim0 >= sim - FIRST_FRAME_SLACK:
            return k0, float(sim0), cut_into(scores, k0), 0
    return k, float(sim), float(cut), int(k - k0)


def median_image(frames: np.ndarray, samples: int = 64):
    """窗口内逐像素时间中位数。

    台标、硬字幕这类**恒定叠加层**在每个像素上不随时间变化，
    减掉中位图就能还原干净画面。帧太少时中位数不稳，返回 None。
    """
    if len(frames) < 8:
        return None
    n = len(frames)
    if n > samples:
        idx = np.linspace(0, n - 1, samples).astype(int)
        picked = frames[idx]
    else:
        picked = frames
    return np.median(picked.reshape(len(picked), -1).astype(np.float64),
                     axis=0).reshape(frames.shape[1:]).astype(np.float32)


def subtract_median(frames: np.ndarray, median):
    """减掉中位图并把 128 当作新零点，保持 uint8 范围。"""
    if median is None:
        return frames
    out = frames.astype(np.float32) - median[None, :, :] + 128.0
    return np.clip(out, 0.0, 255.0)
