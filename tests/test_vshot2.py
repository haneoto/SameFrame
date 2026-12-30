"""vshot2 的自动化测试。

只测纯计算部分（不依赖 ffmpeg），跑得快：

    python tests\test_vshot2.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vshot2 import audioalign as aa
from vshot2 import ffmpeg as ff
from vshot2 import matchcore as mc
from vshot2 import naming, pipeline, worker

PASSED = 0
FAILED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print("  OK   %s" % name)
    else:
        FAILED += 1
        print("  FAIL %s  %s" % (name, detail))


def synth_shot(n: int, seed: int, size=(136, 240), step: int = 1) -> np.ndarray:
    """造 n 帧同一镜头的画面：从一张大纹理上按 1 像素步长平移裁切。

    用平移而不是加噪声，是为了让相邻帧「很像但不相同」（ncc≈0.99），
    隔开几帧后才明显不同——真实视频就是这个衰减速度。纯随机噪声会让
    相邻帧也毫不相关，纯常数又会让所有帧一模一样，两者都测不出问题。
    """
    rng = np.random.default_rng(seed)
    h, w = size
    small = rng.normal(128, 55, (h // 12 + 2, (w + n * step) // 12 + 2))
    big = Image.fromarray(small.astype(np.float32), mode="F").resize(
        (w + n * step, h), Image.BICUBIC)
    canvas = np.asarray(big, dtype=np.float32)
    canvas = (canvas - canvas.mean()) / (canvas.std() + 1e-6) * 42.0 + 128.0
    out = np.empty((n,) + size, dtype=np.float32)
    for i in range(n):
        out[i] = np.clip(canvas[:, i * step:i * step + w], 0, 255)
    return out


def test_ncc():
    a = np.arange(100, dtype=np.float32).reshape(10, 10)
    check("ncc 自己与自己为 1", abs(mc.ncc(a, a) - 1.0) < 1e-9)
    check("ncc 与反相为 -1", abs(mc.ncc(a, 255.0 - a) + 1.0) < 1e-6)
    flat = np.full((10, 10), 7.0, dtype=np.float32)
    check("ncc 常数图为 0", mc.ncc(flat, flat) == 0.0)


def test_jump_scores():
    shot_a = synth_shot(10, 1)
    shot_b = synth_shot(10, 2)
    frames = np.concatenate([shot_a, shot_b])
    scores = mc.jump_scores(frames)
    check("跳变量长度 = 帧数 - 1", len(scores) == len(frames) - 1,
          "%d vs %d" % (len(scores), len(frames) - 1))
    cut = int(np.argmax(scores))
    check("切点落在第 10 帧之前", cut == 9, "argmax=%d" % cut)
    check("切点跳变显著", scores[9] > mc.CUT_STRONG,
          "%.1f" % scores[9])
    check("镜头内跳变很小", float(scores[3]) < mc.CUT_WEAK,
          "%.1f" % scores[3])


def test_strongest_cut():
    frames = np.concatenate([synth_shot(10, 1), synth_shot(10, 2)])
    scores = mc.jump_scores(frames)
    k, value = mc.strongest_cut(scores)
    check("strongest_cut 返回新镜头首帧", k == 10, "k=%s" % k)
    check("strongest_cut 强度合理", value > mc.CUT_STRONG, "%.1f" % value)

    flat = np.zeros(20, dtype=np.float64)
    k2, _ = mc.strongest_cut(flat)
    check("无切点时返回 None", k2 is None)


def test_shot_start():
    frames = np.concatenate([synth_shot(10, 1), synth_shot(10, 2)])
    check("镜头首帧自身不动", mc.shot_start(frames, 10) == 10)
    check("镜头内第 3 帧回退到首帧", mc.shot_start(frames, 12) == 10)
    check("镜头内第 7 帧回退到首帧", mc.shot_start(frames, 17) == 10)
    check("旧镜头内第 2 帧回退到旧首帧", mc.shot_start(frames, 1) == 0)
    # 回退有上限：离镜头首帧太远时不硬拽，免得把画面挪走
    check("超过回退上限就停在原处", mc.shot_start(frames, 19) == 19 - mc.SNAP_FRAMES,
          "k=%s" % mc.shot_start(frames, 19))


def test_best_in_window():
    ref = synth_shot(1, 5)[0]
    frames = np.concatenate([synth_shot(10, 1), ref[None, :, :],
                             synth_shot(10, 2)])
    k, sim, _ = mc.best_in_window(frames, ref)
    check("best_in_window 找到插入帧", k == 10, "k=%s" % k)
    check("best_in_window 相似度高", sim > 0.99, "%.4f" % sim)

    empty = np.zeros((0, 136, 240), dtype=np.float32)
    k2, sim2, _ = mc.best_in_window(empty, ref)
    check("空窗口返回 None", k2 is None and sim2 == 0.0)


def test_best_first_frame():
    # 复制帧场景：同一画面重复两帧，应取靠前的
    ref = synth_shot(1, 5)[0]
    dup = np.concatenate([synth_shot(6, 1), ref[None, :, :], ref[None, :, :],
                          synth_shot(6, 2)])
    k, sim, _, lead = mc.best_first_frame(dup, ref)
    check("复制帧时取靠前一帧", k == 6, "k=%s lead=%s" % (k, lead))
    check("复制帧相似度满分", sim > 0.999, "%.4f" % sim)
    check("首帧 lead 为 0", lead == 0, "lead=%s" % lead)

    # 内容优先：镜头首帧与基准不同、第 3 帧才一致时，应保留第 3 帧
    shot = synth_shot(12, 9)
    shot[0] = synth_shot(1, 77)[0]        # 首帧是别的内容
    ref2 = shot[3].copy()
    k2, sim2, _, lead2 = mc.best_first_frame(shot, ref2)
    check("内容优先时不强退首帧", k2 == 3 and lead2 == 2,
          "k=%s lead=%s" % (k2, lead2))
    check("内容优先时相似度满分", sim2 > 0.999, "%.4f" % sim2)

    # 首帧确实同样好时才回退（复制帧/静止镜头）
    static = np.repeat(synth_shot(1, 21), 10, axis=0)
    k3, sim3, _, lead3 = mc.best_first_frame(static, static[7].copy())
    check("静止镜头回退到首帧", k3 == 0 and lead3 == 0,
          "k=%s lead=%s" % (k3, lead3))


def test_median_helpers():
    n = 12
    frames = np.zeros((n, 136, 240), dtype=np.float32)
    for i in range(n):
        frames[i] = np.random.default_rng(i).normal(128, 30, (136, 240))
    frames[:, 100:120, 200:230] = 245.0        # 恒定叠加层
    med = mc.median_image(frames)
    check("median_image 返回正确形状", med is not None and med.shape == (136, 240))
    check("中位图保留叠加层", float(med[110, 210]) > 240, "%.1f" % med[110, 210])
    clean = mc.subtract_median(frames, med)
    check("减中位后叠加层消失", abs(float(clean[0, 110, 210]) - 128) < 6,
          "%.1f" % clean[0, 110, 210])
    check("减中位后画面仍有内容", float(clean[:, 10:90, 10:190].std()) > 15,
          "%.1f" % clean[:, 10:90, 10:190].std())

    few = np.zeros((4, 136, 240), dtype=np.float32)
    check("帧太少时 median_image 返回 None", mc.median_image(few) is None)
    check("median 为 None 时原样返回",
          mc.subtract_median(frames, None) is frames)


def test_audio_envelope():
    sr = aa.SR
    tone = np.sin(2 * np.pi * 440 * np.arange(sr * 3) / sr).astype(np.float32)
    env = aa.envelope(tone)
    check("包络长度 = 时长 / 步长", abs(len(env) - 3 / aa.HOP) <= 1,
          "%d vs %.1f" % (len(env), 3 / aa.HOP))
    check("包络非空", len(env) > 10)


def test_audio_estimate_identical():
    rng = np.random.default_rng(11)
    env = np.cumsum(rng.normal(0, 1, 4000))
    env = np.abs(env)
    off = aa.estimate(env, env.copy())
    check("相同音频偏移为 0", abs(off.seconds) < 0.01, "%.3f" % off.seconds)
    check("相同音频判为可信", off.ok, off.detail)


def test_audio_estimate_shift():
    rng = np.random.default_rng(12)
    base = np.abs(np.cumsum(rng.normal(0, 1, 6000)))
    shift = 10          # 10 格 = 0.5 秒
    moved = np.concatenate([np.zeros(shift), base[:-shift]])
    off = aa.estimate(base, moved)
    check("注入 +0.5 秒被检出", abs(off.seconds - 0.5) < 0.06,
          "%.3f" % off.seconds)


def test_audio_estimate_big_shift():
    """片头差远超分段搜索窗（±30 秒）时也必须能解出来。

    实测某剧两版片头差 114.6 秒，旧实现每段只在 ±30 秒内搜，
    于是全部段落得分 0.12~0.29，最终报「各段都找不到可靠对齐」。
    """
    rng = np.random.default_rng(13)
    base = np.abs(np.cumsum(rng.normal(0, 1, 20000))).astype(np.float32)
    for cells in (2292, -2292, 1000):
        if cells >= 0:
            moved = np.concatenate([np.zeros(cells, np.float32), base,
                                    np.zeros(2000, np.float32)])
        else:
            moved = np.concatenate([base[-cells:],
                                    np.zeros(2000, np.float32)])
        off = aa.estimate(base, moved)
        want = cells * aa.HOP
        check("注入 %+.2f 秒（超窗）被检出" % want,
              abs(off.seconds - want) < 0.1 and off.ok,
              "%.3f ok=%s %s" % (off.seconds, off.ok, off.detail))


def test_audio_estimate_negative_shift():
    """cur 的片头比 ref 长（偏移为负）时，不能因为峰被窗口裁掉就误判为 0。"""
    rng = np.random.default_rng(14)
    base = np.abs(np.cumsum(rng.normal(0, 1, 12000))).astype(np.float32)
    moved = np.concatenate([np.zeros(400, np.float32), base,
                            np.zeros(2000, np.float32)])
    off = aa.estimate(base, moved)
    check("负向偏移不会被误判成 0",
          abs(off.seconds - 20.0) < 0.1 and off.ok,
          "%.3f ok=%s" % (off.seconds, off.ok))


def test_window_spans():
    check("正常片长给 3 个窗口", len(aa.window_spans(2675.0)) == 3)
    spans = aa.window_spans(2675.0)
    check("窗口留出了搜索余量", all(s >= aa.WIN_SEARCH for s in spans),
          str(spans))
    check("窗口不贴片尾",
          all(s + aa.WIN_LEN <= 2675.0 - aa.WIN_SEARCH + 1e-6 for s in spans),
          str(spans))
    check("片子太短时不给窗口", aa.window_spans(30.0) == [])
    check("片长未知时不给窗口", aa.window_spans(0.0) == [])


def test_window_match_shift():
    """短窗口路径：注入已知偏移，必须解对。

    构造方式：cur 的起点比窗口起点提前 pad 秒，所以 ref 的第 0 格
    落在 cur 的第 pad + cells 格上，偏移就是 cells 格。
    """
    rng = np.random.default_rng(21)
    base = np.abs(np.cumsum(rng.normal(0, 1, 20000))).astype(np.float32)
    seg = int(aa.WIN_LEN / aa.HOP)
    pad = int(aa.WIN_SEARCH / aa.HOP)
    for cells in (0, 88, -88, 300):
        cur = np.concatenate([np.zeros(pad + cells, np.float32), base,
                              np.zeros(4000, np.float32)])
        off = aa.match_window(base[:seg], cur)
        want = cells * aa.HOP
        check("窗口注入 %+.1f 秒被检出" % want,
              abs(off.seconds - want) < 0.1 and off.ok,
              "%.3f ok=%s %s" % (off.seconds, off.ok, off.detail))


def test_window_match_rejects_out_of_range():
    """真偏移超出搜索范围时必须报不可信，不能硬凑一个数出来。"""
    rng = np.random.default_rng(22)
    base = np.abs(np.cumsum(rng.normal(0, 1, 20000))).astype(np.float32)
    seg = int(aa.WIN_LEN / aa.HOP)
    pad = int(aa.WIN_SEARCH / aa.HOP)
    far = int(60 / aa.HOP)          # 人为错开 60 秒，超出 ±20 秒
    cur = np.concatenate([np.zeros(pad + far, np.float32), base,
                          np.zeros(4000, np.float32)])
    off = aa.match_window(base[:seg], cur)
    check("超范围错位判为不可信", not off.ok,
          "%.2f ok=%s %s" % (off.seconds, off.ok, off.detail))


def test_combine():
    ok = [aa.Offset(4.4, 0.9, True, ""), aa.Offset(4.4, 0.9, True, ""),
          aa.Offset(4.4, 0.9, True, "")]
    r = aa.combine(ok)
    check("全一致取该值", abs(r.seconds - 4.4) < 0.01 and r.ok,
          "%.2f %s" % (r.seconds, r.detail))
    mixed = [aa.Offset(4.4, 0.9, True, ""), aa.Offset(4.4, 0.9, True, ""),
             aa.Offset(-9.0, 0.9, True, "")]
    r = aa.combine(mixed)
    check("多数一致仍采信", abs(r.seconds - 4.4) < 0.01 and r.ok, r.detail)
    bad = [aa.Offset(1.0, 0.9, True, ""), aa.Offset(-5.0, 0.9, True, ""),
           aa.Offset(12.0, 0.9, True, "")]
    r = aa.combine(bad)
    check("全散开判不可信", not r.ok, r.detail)
    r = aa.combine([aa.Offset(0, 0, False, "x")])
    check("没有可信窗口时判不可信", not r.ok, r.detail)


def test_thresholds():
    check("同一帧阈值高于疑似", mc.SAME_FRAME > mc.LOOSE_FRAME)
    check("疑似阈值在合理区间", 0.5 < mc.LOOSE_FRAME < 0.99)
    check("首帧宽容度很小", 0 < mc.FIRST_FRAME_SLACK < 0.01)


def test_content_filter():
    """统一分辨率的滤镜串。只查拼接是否正确，不跑 ffmpeg。"""
    full = ff.Crop(width=1920, height=960, left=0, top=60)

    bars = ff.content_filter(full, 3840, 2160, keep_bars=True)
    check("补黑边时先裁再等比缩放",
          bars.startswith("crop=1920:960:0:60,scale=3840:2160:")
          and "force_original_aspect_ratio=decrease" in bars
          and "pad=3840:2160:" in bars, bars[:90])
    check("补黑边用 bicubic", "flags=bicubic" in bars)
    check("缩放带高精度取整", "accurate_rnd" in bars and "full_chroma_int" in bars)

    fill = ff.content_filter(full, 3840, 2160, keep_bars=False)
    check("填满时不留 pad", "pad=" not in fill, fill[:90])
    check("填满时仍先裁黑边", fill.startswith("crop=1920:960:0:60,"))
    check("填满用放大再裁切",
          "force_original_aspect_ratio=increase" in fill
          and fill.endswith("crop=3840:2160,setsar=1"), fill[-60:])
    check("填满不拉伸（没有不带比例的 scale）",
          "force_original_aspect_ratio" in fill, fill[:90])

    bare = ff.content_filter(None, 1920, 1080, keep_bars=True)
    check("探测不到黑边时不加 crop", not bare.startswith("crop="), bare[:60])
    check("探测不到黑边时仍补 pad", "pad=1920:1080:" in bare)

    # 解码矩阵：不指定时 ffmpeg 对无标记的流一律按 bt601，1080p 会偏红
    mat = ff.content_filter(full, 3840, 2160, keep_bars=True, matrix="bt709")
    check("给了矩阵就写进 scale",
          "in_color_matrix=bt709" in mat and "in_range=tv" in mat, mat[:140])
    check("没给矩阵时不乱写", "in_color_matrix" not in bars, bars[:140])

    # 奇数裁切点：yuv420 的色度是半分辨率，会错半像素、画面缩 2~4 行
    odd = ff.Crop(width=1920, height=817, left=0, top=131)
    odd_f = ff.content_filter(odd, 3840, 2160, keep_bars=True, depth=8)
    check("奇数裁切先转 yuv444", odd_f.startswith("format=yuv444p,"), odd_f[:60])
    even_f = ff.content_filter(ff.Crop(3840, 1634, 0, 0), 3840, 2160,
                               keep_bars=True, depth=10)
    check("偶数裁切不转 444", not even_f.startswith("format="), even_f[:60])
    deep = ff.content_filter(odd, 3840, 2160, keep_bars=True, depth=10)
    check("10bit 片源转 444p10le", deep.startswith("format=yuv444p10le,"), deep[:60])


def test_screenshot_filter():
    """模式B 单帧导出的滤镜串：色调映射 + 统一画布。只查拼接，不跑 ffmpeg。"""
    sdr = ff.VideoInfo(path="a.mp4", width=1920, height=1080, pix_fmt="yuv420p",
                       color_space="bt709")
    hdr = ff.VideoInfo(path="b.mkv", width=3840, height=2160, pix_fmt="yuv420p10le",
                       color_transfer="smpte2084", color_primaries="bt2020",
                       color_space="bt2020nc")
    crop = ff.Crop(width=1920, height=960, left=0, top=60)

    check("不统一时不加画布滤镜（SDR 无滤镜）",
          ff.screenshot_filter(sdr, ff.TONEMAP_AUTO) is None)
    check("不统一时 HDR 只有色调映射链",
          ff.screenshot_filter(hdr, ff.TONEMAP_AUTO) == ff.TONEMAP_CHAIN)

    vf = ff.screenshot_filter(sdr, ff.TONEMAP_AUTO, (3840, 2160), crop, keep_bars=True)
    check("SDR 统一画布：先裁黑边再等比补黑边",
          vf.startswith("crop=1920:960:0:60,scale=3840:2160:")
          and "pad=3840:2160:" in vf, vf[:120])
    check("SDR 统一画布带解码矩阵", "in_color_matrix=bt709" in vf, vf[:200])
    check("统一画布最后转 rgb24", vf.endswith("format=rgb24"), vf[-40:])
    fill = ff.screenshot_filter(sdr, ff.TONEMAP_AUTO, (3840, 2160), crop, keep_bars=False)
    check("统一画布填满：放大再裁切、不补边",
          "force_original_aspect_ratio=increase" in fill and "pad=" not in fill,
          fill[:120])
    whole = ff.screenshot_filter(sdr, ff.TONEMAP_AUTO, (1920, 1080))
    check("探测不到黑边：整帧缩放不裁", whole.startswith("scale=1920:1080:"), whole[:80])

    hv = ff.screenshot_filter(hdr, ff.TONEMAP_AUTO, (3840, 2160),
                              ff.Crop(3840, 1600, 0, 280), keep_bars=True)
    check("HDR：先色调映射再统一画布",
          hv.startswith(ff.TONEMAP_CHAIN + ",crop=3840:1600:0:280,scale=3840:2160:"),
          hv[:150])
    check("色调映射后不再指定解码矩阵", "in_color_matrix" not in hv)
    raw = ff.screenshot_filter(hdr, ff.TONEMAP_OFF, (1920, 1080), None)
    check("关闭色调映射时仍输出统一画布",
          "scale=1920:1080:" in raw and "tonemap" not in raw, raw[:120])


def test_sdr_brightness():
    """SDR 亮度（尼特）是目标显示白点：越大成片越暗；zscale 回退链与 MPC 同向。"""
    check("默认 100 尼特与旧链完全一致",
          ff.tonemap_chain() == ff.TONEMAP_CHAIN and "npl=100," in ff.TONEMAP_CHAIN,
          ff.tonemap_chain()[:50])
    check("默认强制映射链不变", ff.force_tonemap_chain() == ff.FORCE_TONEMAP_CHAIN)
    # 与 PotPlayer/MPC 同向：尼特是目标屏幕亮度，越大成片码值越低、越暗
    brighter = ff.tonemap_chain(75)
    darker = ff.tonemap_chain(125)
    check("75 尼特 → npl=75（更亮）", "zscale=t=linear:npl=75," in brighter, brighter[:60])
    check("125 尼特 → npl=125（更暗）", "zscale=t=linear:npl=125," in darker, darker[:60])
    check("除 npl 外滤镜链不变",
          brighter.replace("npl=75,", "npl=100,") == ff.TONEMAP_CHAIN
          and darker.replace("npl=125,", "npl=100,") == ff.TONEMAP_CHAIN)
    check("范围外夹到 50–300", ff.tonemap_chain(9999) == ff.tonemap_chain(300)
          and ff.tonemap_chain(1) == ff.tonemap_chain(50))
    check("坏值回落默认 100", ff.tonemap_chain("x") == ff.TONEMAP_CHAIN
          and ff.tonemap_chain(float("nan")) == ff.TONEMAP_CHAIN)
    check("hable 链随亮度变且保持 yuv420p",
          "npl=125," in ff.hdr_tonemap_chain(125)
          and ff.hdr_tonemap_chain(125).endswith("format=yuv420p"))
    check("扫描/默认 HDR_FILTER 固定默认亮度", ff.HDR_FILTER == ff.hdr_tonemap_chain(100))

    hdr = ff.VideoInfo(path="b.mkv", width=3840, height=2160, pix_fmt="yuv420p10le",
                       color_transfer="smpte2084", color_primaries="bt2020",
                       color_space="bt2020nc")
    sdr = ff.VideoInfo(path="a.mp4", width=1920, height=1080, pix_fmt="yuv420p",
                       color_space="bt709")
    check("hdr_filter 导出链带亮度", "npl=125," in ff.hdr_filter(hdr, 125))
    check("SDR 片源 hdr_filter 不带链", ff.hdr_filter(sdr, 125) == "")
    vf = ff.screenshot_filter(hdr, ff.TONEMAP_AUTO, sdr_nits=125)
    check("模式B 导出链跟随亮度", vf == ff.tonemap_chain(125), vf[:60])
    vf = ff.screenshot_filter(hdr, ff.TONEMAP_AUTO, canvas=(3840, 2160), sdr_nits=75)
    check("模式B 带画布时也带亮度", vf.startswith(ff.tonemap_chain(75) + ",scale="), vf[:160])
    check("关闭映射后亮度参数无效",
          ff.screenshot_filter(hdr, ff.TONEMAP_OFF, sdr_nits=200) is None)


def test_mpc_tonemap():
    """MPC VR「元数据」Spline：峰值选取、尼特方向、链路分流。"""
    from vshot2 import mpc_tonemap as mpc
    check("峰值取 MaxCLL", mpc.peak_nits(1200, 4000, 100) == 1200)
    check("MaxCLL 无效回落 mastering", mpc.peak_nits(0, 1000, 100) == 1000
          and mpc.peak_nits(5, 800, 100) == 800)
    check("全缺省按 1000 尼特", mpc.peak_nits(0, 0, 100) == 1000)
    check("峰值夹到 D+1 至 10000", mpc.peak_nits(50, 0, 100) == 101
          and mpc.peak_nits(12000, 0, 100) == 10000)

    def pq16(nits):
        code = float(mpc._linear_to_pq(np.array(np.float32(nits), dtype=np.float32)))
        return int(round(code * 65535))

    def gray(nits, display, peak=1000):
        raw = np.full((2, 2, 3), pq16(nits), dtype=np.uint16)
        return mpc.tonemap_frame_rgb48(raw, display, peak)

    g75, g100, g125 = gray(100, 75), gray(100, 100), gray(100, 125)
    check("灰色输入输出无偏色",
          all(int(x[0, 0, 0]) == int(x[0, 0, 1]) == int(x[0, 0, 2]) for x in (g75, g100, g125)),
          "%s" % [int(x[0, 0, 0]) for x in (g75, g100, g125)])
    check("SDR 尼特越大成片越暗",
          int(g75[0, 0, 0]) > int(g100[0, 0, 0]) > int(g125[0, 0, 0]),
          "75→%d 100→%d 125→%d" % (int(g75[0, 0, 0]), int(g100[0, 0, 0]), int(g125[0, 0, 0])))
    check("输出是 uint8", g100.dtype == np.uint8 and g100.shape == (2, 2, 3))
    lo = gray(1000, 100, 1000)
    hi = gray(1000, 100, 4000)
    check("内容峰值越高同一高光映射得越低（曲线更缓）",
          int(lo[0, 0, 0]) > int(hi[0, 0, 0]),
          "P=1000→%d P=4000→%d" % (int(lo[0, 0, 0]), int(hi[0, 0, 0])))
    # 输出亮度不超过白点：纯白 PQ 输入也不会溢出成 255 以上
    white = gray(10000, 100, 1000)
    check("极端高光受控不溢出", int(white.max()) <= 255 and int(white[0, 0, 0]) > int(g100[0, 0, 0]),
          str(int(white[0, 0, 0])))

    # ---- Fixed（固定值 Hable）：不看内容峰值，方向仍是尼特越大越暗
    def fixed_gray(nits, display, peak=1000):
        raw = np.full((2, 2, 3), pq16(nits), dtype=np.uint16)
        return mpc.tonemap_frame_rgb48(raw, display, peak, method=mpc.METHOD_FIXED)

    f75, f100, f125 = fixed_gray(100, 75), fixed_gray(100, 100), fixed_gray(100, 125)
    check("Fixed 灰色无偏色",
          all(int(x[0, 0, 0]) == int(x[0, 0, 1]) == int(x[0, 0, 2]) for x in (f75, f100, f125)))
    check("Fixed 尼特越大成片越暗",
          int(f75[0, 0, 0]) > int(f100[0, 0, 0]) > int(f125[0, 0, 0]),
          "75→%d 100→%d 125→%d" % (int(f75[0, 0, 0]), int(f100[0, 0, 0]), int(f125[0, 0, 0])))
    check("Fixed 完全忽略内容峰值",
          np.array_equal(fixed_gray(100, 100, 1000), fixed_gray(100, 100, 4000)))
    check("Fixed(Hable) 与 Metadata(Spline) 是两条曲线", not np.array_equal(f100, g100) and int(f100[0, 0, 0]) < int(g100[0, 0, 0]))
    check("HDR10 方式默认元数据、坏值回落元数据",
          ff.normalize_hdr_method(None) == ff.HDR_METHOD_METADATA
          and ff.normalize_hdr_method("fixed") == ff.HDR_METHOD_FIXED
          and ff.normalize_hdr_method("measured") == ff.HDR_METHOD_METADATA)
    try:
        mpc.tonemap_frame_rgb48(np.zeros((1, 1, 3), dtype=np.uint16), 100, 1000, method="measured")
        raised = False
    except ValueError:
        raised = True
    check("未实现的实测值明确报错", raised)

    hdr = ff.VideoInfo(path="b.mkv", width=3840, height=2160, pix_fmt="yuv420p10le",
                       color_transfer="smpte2084", color_primaries="bt2020",
                       color_space="bt2020nc")
    hlg = ff.VideoInfo(path="h.mkv", color_transfer="arib-std-b67", color_primaries="bt2020")
    dv = ff.VideoInfo(path="d.mkv", color_transfer="smpte2084", dv_profile=8)
    check("HDR10 开启映射走 MPC", ff._use_mpc_export(hdr, ff.TONEMAP_AUTO)
          and ff._use_mpc_export(hdr, ff.TONEMAP_ALWAYS))
    check("关闭映射不启用 MPC 导出", not ff._use_mpc_export(hdr, ff.TONEMAP_OFF))
    check("HLG 与 Dolby Vision 不冒充 HDR10 MPC",
          not ff._use_mpc_export(hlg, ff.TONEMAP_AUTO) and not ff._use_mpc_export(dv, ff.TONEMAP_AUTO))


def test_dv_unified():
    """所有 DV 配置档、模式 A/B 同链：RPU-aware libplacebo + BT.2390 + perceptual。"""
    dv5 = ff.VideoInfo(path="dv5.mp4", color_transfer="smpte2084", dv_profile=5)
    dv8 = ff.VideoInfo(path="dv8.mp4", color_transfer="smpte2084", dv_profile=8)
    chain = ff.DV_LIBPLACEBO_CHAIN
    check("DV 链显式 RPU/BT2390/perceptual/10bit",
          all(s in chain for s in ("libplacebo=", "apply_dolbyvision=1", "tonemapping=bt.2390",
                                    "gamut_mode=perceptual", "format=yuv420p10le")))
    check("DV 经验饱和度 0.78 已写入链", ff.DV_SATURATION == 0.78
          and "saturation=0.78" in chain)
    check("DV 最终 RGB 在 libplacebo 外转换",
          ff.DV_TONEMAP_CHAIN == chain + ",format=rgb24"
          and ",format=rgb24" not in chain and ":format=rgb24" not in chain)
    check("模式 A 所有 DV 同链，不按 Profile 分支",
          ff.hdr_filter(dv5, 100) == ff.hdr_filter(dv8, 100) == ff.DOVI_FILTER == chain)
    check("DV 不受 SDR 亮度影响", ff.hdr_filter(dv5, 75) == ff.hdr_filter(dv8, 300) == chain)
    check("DV 不再走旧 zscale/hable", "zscale" not in chain and "hable" not in chain)
    check("模式 B 所有 DV 在 AUTO/ALWAYS 下都走 10bit DV 基链",
          all(ff._tonemap_chain(d, m, 100) == ff.DV_LIBPLACEBO_CHAIN
              for d in (dv5, dv8) for m in (ff.TONEMAP_AUTO, ff.TONEMAP_ALWAYS)))
    check("模式 B 不缩放时由外层追加一次 RGB 输出",
          ff.screenshot_filter(dv5, ff.TONEMAP_AUTO) == ff.DV_TONEMAP_CHAIN
          and ff.screenshot_filter(dv8, ff.TONEMAP_AUTO) == ff.DV_TONEMAP_CHAIN)
    vf_dv = ff.screenshot_filter(dv5, ff.TONEMAP_AUTO, (960, 540))
    expected = ff.DV_LIBPLACEBO_CHAIN + "," + ff.content_filter(
        None, 960, 540, True, matrix=None, depth=10, full_range=True) + ",format=rgb24"
    check("模式 B DV 有画布时先在 10bit YUV 缩放再转 RGB",
          vf_dv == expected and vf_dv.count("format=rgb24") == 1
          and vf_dv.endswith("format=rgb24"))
    check("DV 不进入 MPC HDR10 链",
          not ff._use_mpc_export(dv5, ff.TONEMAP_AUTO)
          and not ff._use_mpc_export(dv8, ff.TONEMAP_ALWAYS))
    # 模式A save_png 会在此链后追加 format=rgb24；模式B 的链已带 rgb24
    sdr = ff.VideoInfo(path="s.mp4", color_transfer="bt709")
    check("SDR 仍不需要映射", ff.hdr_filter(sdr, 100) == "")

def test_decode_matrix():
    """无色彩标记时按分辨率推断矩阵：HD 及以上 709，SD 用 601。"""
    def info(h, space=""):
        return ff.VideoInfo(path="x", width=1920, height=h, color_space=space)

    check("1080p 无标记推断 bt709", info(1080).matrix == "bt709", info(1080).matrix)
    check("2160p 无标记推断 bt709", info(2160).matrix == "bt709")
    check("720p 边界算 HD", info(720).matrix == "bt709")
    check("480p 无标记推断 bt470bg", info(480).matrix == "bt470bg", info(480).matrix)
    check("有 bt709 标记就用标记", info(480, "bt709").matrix == "bt709")
    check("有 bt470bg 标记就用标记", info(1080, "bt470bg").matrix == "bt470bg")
    check("有 smpte170m 标记就用标记",
          info(1080, "smpte170m").matrix == "smpte170m")


def test_bit_depth_parse():
    """pix_fmt 带 le/be 后缀也要认得出位深。"""
    def depth(pix):
        return ff.VideoInfo(path="x", pix_fmt=pix).bit_depth

    check("yuv420p 是 8bit", depth("yuv420p") == 8)
    check("yuv420p10le 是 10bit", depth("yuv420p10le") == 10, str(depth("yuv420p10le")))
    check("yuv444p12le 是 12bit", depth("yuv444p12le") == 12)
    check("p010 是 10bit", depth("p010") == 10)
    check("gray10le 是 10bit", depth("gray10le") == 10)


def test_frame_naming():
    """导出文件名用「帧号,帧率」。"""
    check("25fps 第 22691 帧", pipeline.frame_of(907.642, 25.0) == 22691,
          str(pipeline.frame_of(907.642, 25.0)))
    check("50fps 换算成两倍帧号", pipeline.frame_of(907.642, 50.0) == 45382,
          str(pipeline.frame_of(907.642, 50.0)))
    check("fps 未知时按 25 算", pipeline.frame_of(100.0, 0.0) == 2500)
    check("负数不产生负帧号", pipeline.frame_of(-3.0, 25.0) == 0)
    check("帧率文本 25 不带小数", naming.format_fps(25.0) == "25")
    check("帧率文本 23.976 保留三位",
          naming.format_fps(23.976) == "23.976")
    check("点文件夹用帧号,帧率",
          pipeline.point_folder(1, 907.642, 25.0) == "point-01_22691,25",
          pipeline.point_folder(1, 907.642, 25.0))
    check("点文件夹序号补零",
          pipeline.point_folder(12, 40.0, 50.0) == "point-12_2000,50",
          pipeline.point_folder(12, 40.0, 50.0))


def test_small_bars():
    """细黑边不算 letterbox，不裁。"""
    check("上下各 140 像素的 letterbox 保留",
          ff.trim_small_bars(ff.Crop(1920, 800, 0, 140), 1920, 1080)
          == ff.Crop(1920, 800, 0, 140))
    check("上下各 2 像素当作没有黑边",
          ff.trim_small_bars(ff.Crop(1920, 1076, 0, 2), 1920, 1080) is None)
    check("只有下边 6 像素也忽略",
          ff.trim_small_bars(ff.Crop(1920, 1074, 0, 0), 1920, 1080) is None)
    check("4K 左右各 10 像素在阈值内",
          ff.trim_small_bars(ff.Crop(3820, 2160, 10, 0), 3840, 2160) is None)
    check("4K 左右各 40 像素是真黑边",
          ff.trim_small_bars(ff.Crop(3760, 2160, 40, 0), 3840, 2160)
          == ff.Crop(3760, 2160, 40, 0))
    check("8 像素起步", ff.min_bar(1920) == 10 and ff.min_bar(320) == 8,
          "%d/%d" % (ff.min_bar(1920), ff.min_bar(320)))
    check("一边黑边被忽略、另一边保留时只裁保留的那边",
          ff.trim_small_bars(ff.Crop(1900, 800, 20, 140), 1920, 1080)
          == ff.Crop(1900, 800, 20, 140))


def test_content_bounds():
    """黑边判定：只认纯黑整行/列，暗场画面边缘发黑不能误裁。"""
    letter = np.zeros((1080, 1920), dtype=np.uint8)
    letter[60:1020, :] = 40
    letter[1020, :20] = 5  # 边界行少量编码振铃，仍算黑边
    b = ff.content_bounds(letter)
    check("上下 60 像素黑边裁准", b == ff.Crop(1920, 960, 0, 60), str(b))
    check("裁完保留真实 letterbox",
          ff.trim_small_bars(b, 1920, 1080) == ff.Crop(1920, 960, 0, 60))

    dark = np.zeros((960, 1920), dtype=np.uint8)
    dark[:, :32] = np.tile((np.arange(960) % 5).astype(np.uint8), (32, 1)).T
    dark[:, 32:1888] = 90
    dark[:, 1888:] = np.tile((np.arange(960) % 5).astype(np.uint8), (32, 1)).T
    b2 = ff.content_bounds(dark)
    check("暗场边缘发黑不当黑边", b2 == ff.Crop(1920, 960, 0, 0), str(b2))
    check("整帧有效时不裁", ff.trim_small_bars(b2, 1920, 960) is None)

    all_black = np.zeros((100, 100), dtype=np.uint8)
    check("全黑帧返回 None", ff.content_bounds(all_black) is None)
    u = ff.union_crop(ff.Crop(1600, 900, 200, 90), ff.Crop(1920, 960, 0, 60))
    check("多帧并集取包围盒", u == ff.Crop(1920, 960, 0, 60), str(u))


def test_crop_ratio():
    wide = ff.Crop(width=3840, height=1606, left=0, top=0)
    check("画幅比 3840x1606 ≈ 2.391", abs(wide.ratio - 2.391) < 0.001,
          "%.4f" % wide.ratio)
    zero = ff.Crop(width=0, height=0, left=0, top=0)
    check("高为 0 时画幅比不炸", zero.ratio == 0.0)


def test_time_labels():
    """结果表的时间与落点显示。"""
    check("毫秒显示", worker._hms(641.96, ms=True) == "10:41.960",
          worker._hms(641.96, ms=True))
    check("毫秒显示带小时", worker._hms(3755.5, ms=True) == "1:02:35.500",
          worker._hms(3755.5, ms=True))
    check("毫秒四舍五入进位",
          worker._hms(59.9999, ms=True) == "1:00.000",
          worker._hms(59.9999, ms=True))
    check("进位到分钟", worker._hms(119.9999, ms=True) == "2:00.000",
          worker._hms(119.9999, ms=True))
    check("默认仍是一位小数", worker._hms(641.94) == "10:41.9",
          worker._hms(641.94))
    check("负值给破折号", worker._hms(-1.0, ms=True) == "—")
    check("落点写成 帧号,帧率",
          worker._frame_label(641.96, 25.0) == "16049,25",
          worker._frame_label(641.96, 25.0))
    check("50fps 落点帧号翻倍",
          worker._frame_label(641.96, 50.0) == "32098,50",
          worker._frame_label(641.96, 50.0))
    check("日志里报帧号而不是秒",
          pipeline._frame_text(815.08, 25.0) == "第 20377 帧",
          pipeline._frame_text(815.08, 25.0))
    check("日志帧号随帧率变",
          pipeline._frame_text(815.08, 50.0) == "第 40754 帧",
          pipeline._frame_text(815.08, 50.0))
    check("日志帧率未知按 25 算",
          pipeline._frame_text(4.0, 0.0) == "第 100 帧",
          pipeline._frame_text(4.0, 0.0))


def test_export_filename():
    """导出的文件名：建子文件夹 / 平铺两种写法。"""
    check("建子文件夹时文件名不带点号",
          naming.export_filename(1, 22691, "25", "版本1", subfolders=True)
          == "版本1_22691,25.png",
          naming.export_filename(1, 22691, "25", "版本1", subfolders=True))
    check("平铺时前面加 point-01_",
          naming.export_filename(1, 22691, "25", "版本1", subfolders=False)
          == "point-01_版本1_22691,25.png",
          naming.export_filename(1, 22691, "25", "版本1", subfolders=False))
    check("平铺时序号补零到两位",
          naming.export_filename(7, 100, "23.976", "v", subfolders=False)
          == "point-07_v_100,23.976.png",
          naming.export_filename(7, 100, "23.976", "v", subfolders=False))
    check("标识为空时用 unnamed",
          naming.export_filename(2, 5, "25", "", subfolders=False)
          == "point-02_unnamed_5,25.png",
          naming.export_filename(2, 5, "25", "", subfolders=False))
    check("标识里的非法字符被清掉",
          naming.export_filename(1, 5, "25", "a/b", subfolders=False)
          == "point-01_a_b_5,25.png",
          naming.export_filename(1, 5, "25", "a/b", subfolders=False))


def test_expand_bracket_path():
    """片名里的 `[Example]` 会被 glob 当成字符类，不能直接丢给 glob。

    真实素材 `[Example.Show].S01E01.mkv` 走 glob 会展开成空，
    整个版本被静默跳过（实测 3 个版本只认出 2 个）。
    """
    import tempfile

    from vshot2.__main__ import _expand

    with tempfile.TemporaryDirectory() as tmp:
        name = "[Example.Show].S01E01.mkv"
        full = os.path.join(tmp, name)
        open(full, "wb").close()
        plain = os.path.join(tmp, "plain.mp4")
        open(plain, "wb").close()
        got = _expand([full, plain])
        check("带方括号的字面路径不被 glob 吞掉", len(got) == 2, str(got))
        check("目录展开仍然工作", len(_expand([tmp])) == 2, str(_expand([tmp])))


def test_fallback_radius():
    """音频对齐不可信时窗口必须放宽，否则偏移本身就错的话整片都找不到。"""
    check("兜底半径远大于默认搜索半径",
          pipeline.FALLBACK_RADIUS > pipeline.SEARCH_RADIUS * 4,
          "%s vs %s" % (pipeline.FALLBACK_RADIUS, pipeline.SEARCH_RADIUS))
    check("兜底半径不至于大到没意义",
          pipeline.FALLBACK_RADIUS <= 30.0, pipeline.FALLBACK_RADIUS)


def test_probe_texts():
    """拖进文件后立刻填表用的那几列文字。"""
    info = ff.VideoInfo(path="a.mp4", width=3840, height=1920,
                        fps=25.0, duration=2756.24, start_time=0.0)
    texts = worker.info_texts(info)
    check("探测成功标可用", texts["state"] == "可用", texts["state"])
    check("帧率取整显示", texts["fps"] == "25", texts["fps"])
    check("时长写成时分", texts["duration"] == "45:56.2", texts["duration"])
    check("画幅写成 宽x高", texts["geometry"] == "3840x1920", texts["geometry"])
    pending = worker.info_texts(None)
    check("没探测到先写省略号", pending["state"] == "…", pending["state"])
    bad = worker.error_texts("读不出来")
    check("探测失败标不可用", bad["state"] == "不可用", bad["state"])
    check("探测失败其余列给破折号", bad["fps"] == "—", bad["fps"])
    check("探测失败保留原因", bad["error"] == "读不出来", bad["error"])


def main() -> int:
    print("== matchcore ==")
    test_ncc()
    test_jump_scores()
    test_strongest_cut()
    test_shot_start()
    test_best_in_window()
    test_best_first_frame()
    test_median_helpers()
    print("== audioalign ==")
    test_audio_envelope()
    test_audio_estimate_identical()
    test_audio_estimate_shift()
    test_audio_estimate_big_shift()
    test_audio_estimate_negative_shift()
    test_window_spans()
    test_window_match_shift()
    test_window_match_rejects_out_of_range()
    test_combine()
    print("== 阈值 ==")
    test_thresholds()
    print("== 统一分辨率 ==")
    test_content_filter()
    test_screenshot_filter()
    test_sdr_brightness()
    test_mpc_tonemap()
    test_dv_unified()
    test_decode_matrix()
    test_bit_depth_parse()
    test_small_bars()
    test_content_bounds()
    test_crop_ratio()
    test_frame_naming()
    print("== 导出命名 ==")
    test_export_filename()
    print("== 输入展开 ==")
    test_expand_bracket_path()
    print("== 兜底窗口 ==")
    test_fallback_radius()
    print("== 显示格式 ==")
    test_time_labels()
    print("== 拖入即探测 ==")
    test_probe_texts()

    print("\n%d 项通过，%d 项失败" % (PASSED, FAILED))
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
