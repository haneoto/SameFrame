# -*- coding: utf-8 -*-
"""MPC Video Renderer 的 HDR10→SDR 转换（CPU 实现）：元数据 Spline 与固定值 Hable。

依据 MPC Video Renderer 0.11.1 的着色器移植（Aleksoid1978/VideoRenderer）：
  Shaders/d3d11/ps_convert_pq_to_sdr_tonemap.hlsl（元数据 Spline）
  Shaders/d3d11/ps_convert_pq_to_sdr.hlsl（固定值 Hable）
  Shaders/convert/hdr_tone_mapping_spline.hlsl、hdr_tone_mapping.hlsl
  Shaders/convert/st2084.hlsl、colorspace_gamut_conversion.hlsl

两种方式共用 PQ 解码、BT.2020→BT.709 色域转换、gamma 2.2 与目标白点 D。

MPC 的 Metadata 方式不是固定的 Hable/Mobius：它用片子声明的峰值（MaxCLL，
没有就用 mastering 峰值，再没有用 1000 尼特）作为内容峰值 P，把 BT.2020
线性光经 BT.2390 样条的 Hermite 曲线压到目标 SDR 白点 D（SDR 亮度尼特）；
颜色部分在亮度通道与 LMS 逐通道曲线之间按饱和度混合，再按显示色域做软限幅，
最后转 BT.709、gamma 2.2。D 越大输出的码值越低，所以界面数值越大成片越暗。

输入是已解码的 PQ 编码 BT.2020 RGB（0..1，0.5 左右代表几百尼特）；本模块只做
HDR10 的静态元数据与 Fixed（固定 Hable）两种方式，不涉及 Dolby Vision / HLG /
MPC 的逐帧 Measured 模式。
"""
from __future__ import annotations

import numpy as np

F32 = np.float32

# 两种已实现的转换方式（与 MPC 的 SDR 转换方式同名）：
#   metadata = 「元数据」：按声明的峰值走 Spline（默认）
#   fixed    = 「固定值」：固定 Hable 曲线，不看内容亮度/元数据
METHOD_METADATA = "metadata"
METHOD_FIXED = "fixed"
METHODS = (METHOD_METADATA, METHOD_FIXED)


def _xy_to_xyz(x: float, y: float) -> np.ndarray:
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def _rgb_to_xyz(primaries) -> np.ndarray:
    cols = [_xy_to_xyz(*p) for p in primaries]
    m = np.stack(cols, axis=1)
    white = _xy_to_xyz(0.3127, 0.3290)
    return m * np.linalg.solve(m, white)[None, :]


# colorspace_gamut_conversion.hlsl: convert_matrix_2020_to_709
_M2020 = _rgb_to_xyz([(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)])
_M709 = _rgb_to_xyz([(0.640, 0.330), (0.300, 0.600), (0.150, 0.060)])
_M_2020_709 = np.linalg.inv(_M709) @ _M2020
_TO_DISPLAY = [[F32(x) for x in row] for row in _M_2020_709]

_M1 = F32(2610.0 / (4096.0 * 4.0))
_M2 = F32((2523.0 / 4096.0) * 128.0)
_C1 = F32(3424.0 / 4096.0)
_C2 = F32((2413.0 / 4096.0) * 32.0)
_C3 = F32((2392.0 / 4096.0) * 32.0)
_TEN_THOUSAND = F32(10000.0)


def _matvec(m, v):
    """HLSL mul(float3x3(行主序), float3 列向量)。v 为三个通道数组。"""
    return [m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]]


def _linear_to_pq(nits):
    """绝对亮度（尼特）→ 归一化 PQ 码值（0..1）。"""
    v = np.maximum(nits, F32(0.0)) / _TEN_THOUSAND
    v = np.power(v, _M1, dtype=np.float32)
    v = (_C1 + _C2 * v) / (F32(1.0) + _C3 * v)
    return np.power(v, _M2, dtype=np.float32)


def _pq_to_linear(code):
    """归一化 PQ 码值（0..1）→ 线性光归一化亮度（1.0 = 10000 尼特）。"""
    v = np.maximum(code, F32(0.0))
    v = np.power(v, F32(1.0 / _M2), dtype=np.float32)
    v = np.maximum(v - _C1, F32(0.0)) / (_C2 - _C3 * v)
    return np.power(v, F32(1.0 / _M1), dtype=np.float32)


# hdr_tone_mapping_spline.hlsl 常量
_FLAT_AT = 4000.0
_LMS_SHARE = 0.2003
_LMS_POWER = 2.73
_RGB_TO_LMS = [[0.412109375, 0.523925781, 0.063964844],
               [0.166748047, 0.720458984, 0.112792969],
               [0.024169922, 0.075439453, 0.900390625]]
_LMS_TO_RGB = [[3.436606694, -2.506452119, 0.069845424],
               [-0.791329556, 1.983600452, -0.192270896],
               [-0.025949900, -0.098913715, 1.124863614]]


def _spline_curve(nits, knee, width, end_val, top):
    """BT.2390 的 Hermite 样条；nits 为绝对线性光（尼特），返回尼特。"""
    e = _linear_to_pq(nits)
    t = np.clip((e - knee) / width, F32(0.0), F32(1.0))
    t2 = t * t
    t3 = t2 * t
    h = ((F32(2.0) * t3 - F32(3.0) * t2 + F32(1.0)) * knee
         + (t3 - F32(2.0) * t2 + t) * width
         + (F32(-2.0) * t3 + F32(3.0) * t2) * end_val)
    # HLSL ST2084ToLinear(x, 10000) = 逆 EOTF(归一化) * 10000 = 尼特
    out = _pq_to_linear(np.minimum(h, top)) * _TEN_THOUSAND
    return np.where(e <= knee, nits, out)


def peak_nits(max_cll: float, max_mastering_nits: float, display_nits: float) -> float:
    """MPC SdrToneMappingPeakNits：取声明的内容峰值，夹到 [D+1, 10000]。"""
    peak = float(max_cll or 0.0)
    if peak <= 10.0:
        peak = float(max_mastering_nits or 0.0)
    if peak <= 10.0:
        peak = 1000.0
    return min(max(peak, float(display_nits) + 1.0), 10000.0)


def tonemap_pq_f32(rgb_pq: np.ndarray, display_nits: float, content_peak: float) -> np.ndarray:
    """输入 HxWx3 float32 PQ RGB（0..1），返回 HxWx3 float32 gamma 2.2 SDR RGB（0..1）。"""
    D = F32(display_nits)
    P = F32(content_peak)
    luminance_scale = _TEN_THOUSAND / D
    rgb = np.clip(rgb_pq, F32(0.0), F32(1.0))
    lin = _pq_to_linear(rgb) * luminance_scale     # 白点 1.0 = 目标显示亮度 D
    nits = [lin[..., c] * D for c in range(3)]     # 各通道绝对亮度（尼特）
    R, G, B = nits
    m_channel = np.maximum(np.maximum(R, G), B)

    # 目标白点 D 决定的曲线参数（整帧常数，预计算成标量）
    top = _linear_to_pq(np.array(D, dtype=F32))
    knee = max(F32(1.5) * top - F32(0.5), F32(0.0))
    width = _linear_to_pq(np.array(max(float(P), _FLAT_AT), dtype=F32)) - knee
    end_val = top
    if P < _FLAT_AT:
        t = (_linear_to_pq(P) - knee) / width
        t2 = t * t
        t3 = t2 * t
        end_val = ((top - (F32(2.0) * t3 - F32(3.0) * t2 + F32(1.0)) * knee
                       - (t3 - F32(2.0) * t2 + t) * width)
                   / (F32(-2.0) * t3 + F32(3.0) * t2))

    Y = F32(0.2627) * R + F32(0.6780) * G + F32(0.0593) * B
    tiny = F32(1.0e-30)
    eR = _linear_to_pq(R)
    eG = _linear_to_pq(G)
    eB = _linear_to_pq(B)
    e_max = np.maximum(np.maximum(eR, eG), eB)
    e_min = np.minimum(np.minimum(eR, eG), eB)
    sat = np.where(e_max > F32(1.0e-6),
                   np.clip(F32(1.0) - e_min / np.maximum(e_max, tiny), F32(0.0), F32(1.0)),
                   F32(0.0))
    Y_safe = np.maximum(Y, tiny)
    N = Y * np.power(np.maximum(m_channel / Y_safe, F32(1.0)), sat, dtype=np.float32)
    N_safe = np.maximum(N, tiny)
    ratio = _spline_curve(N, knee, width, end_val, top) / N_safe
    S = [R * ratio, G * ratio, B * ratio]

    lms = [np.maximum(x, F32(0.0)) for x in _matvec(_RGB_TO_LMS, nits)]
    lms_curve = [_spline_curve(x, knee, width, end_val, top) for x in lms]
    per_channel = [np.maximum(x, F32(0.0)) for x in _matvec(_LMS_TO_RGB, lms_curve)]

    Sd = _matvec(_TO_DISPLAY, S)
    sd_max = np.maximum(np.maximum(Sd[0], Sd[1]), Sd[2])
    rho = np.maximum(sd_max / D, F32(1.0))
    mix = F32(_LMS_SHARE) + F32(1.0 - _LMS_SHARE) * (F32(1.0) - np.power(rho, F32(-_LMS_POWER), dtype=np.float32))
    color = [np.maximum(S[i] * (F32(1.0) - mix) + per_channel[i] * mix, F32(0.0)) for i in range(3)]

    # 着色器的两个提前返回：极黑/无色，或内容峰值不高于目标白点 → 原样输出
    passthrough = (m_channel <= F32(1.0e-6)) | (P <= D)
    color = [np.where(passthrough, nits[i], color[i]) for i in range(3)]

    display_fit = _matvec(_TO_DISPLAY, color)
    fit_max = np.maximum(np.maximum(display_fit[0], display_fit[1]), display_fit[2])
    color = [np.where((fit_max > D) & ~passthrough,
                      color[i] * (D / np.maximum(fit_max, tiny)), color[i]) for i in range(3)]

    # 输出归一化到 2020，再转 709（着色器最后一行 Colorspace_Gamut_Conversion_2020_to_709）
    converted = _matvec(_TO_DISPLAY, [color[i] / D for i in range(3)])
    encoded = [np.power(np.clip(x, F32(0.0), F32(1.0)), F32(1.0 / 2.2), dtype=np.float32) for x in converted]
    return np.stack(encoded, axis=-1)


# 固定值（Fixed）路径：hdr_tone_mapping.hlsl 的 Hable 曲线，输入为以显示白点归一化的线性光。
_HABLE_A, _HABLE_B, _HABLE_C = F32(0.15), F32(0.50), F32(0.10)
_HABLE_D, _HABLE_E, _HABLE_F = F32(0.20), F32(0.02), F32(0.30)


def _hable(x):
    return ((x * (_HABLE_A * x + _HABLE_C * _HABLE_B) + _HABLE_D * _HABLE_E)
            / (x * (_HABLE_A * x + _HABLE_B) + _HABLE_D * _HABLE_F)) - _HABLE_E / _HABLE_F


_HABLE_WHITE = _hable(F32(4.8))


def tonemap_fixed_pq_f32(rgb_pq: np.ndarray, display_nits: float) -> np.ndarray:
    """MPC 固定值：PQ RGB(0..1) 解码到以 D 为白点的线性光，逐通道 Hable，白点归一到 1，转 709 + gamma2.2。"""
    D = F32(display_nits)
    rgb = np.clip(rgb_pq, F32(0.0), F32(1.0))
    lin = _pq_to_linear(rgb) * (_TEN_THOUSAND / D)
    mapped = _hable(lin) / _HABLE_WHITE
    converted = _matvec(_TO_DISPLAY, [mapped[..., c] for c in range(3)])
    encoded = [np.power(np.clip(x, F32(0.0), F32(1.0)), F32(1.0 / 2.2), dtype=np.float32) for x in converted]
    return np.stack(encoded, axis=-1)

def tonemap_frame_rgb48(raw_u16, display_nits: float, content_peak: float | None = None,
                        tile_rows: int = 192, method: str = METHOD_METADATA) -> np.ndarray:
    """HxWx3 uint16（rgb48，PQ 编码 BT.2020）→ HxWx3 uint8 SDR。分块算，4K 下内存占用可控。"""
    if method not in METHODS:
        raise ValueError("未知的 HDR10 转换方式: %r" % (method,))
    if method == METHOD_METADATA and content_peak is None:
        content_peak = 1000.0
    h, w = raw_u16.shape[:2]
    out = np.empty((h, w, 3), dtype=np.uint8)
    step = max(1, int(tile_rows))
    for y0 in range(0, h, step):
        y1 = min(h, y0 + step)
        rgb_pq = raw_u16[y0:y1].astype(F32) / F32(65535.0)
        if method == METHOD_FIXED:
            sdr = tonemap_fixed_pq_f32(rgb_pq, display_nits)
        else:
            sdr = tonemap_pq_f32(rgb_pq, display_nits, content_peak)
        out[y0:y1] = np.clip(np.floor(sdr * F32(255.0) + F32(0.5)), 0, 255).astype(np.uint8)
    return out

