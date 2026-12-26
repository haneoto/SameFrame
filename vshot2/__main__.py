"""命令行入口。

    python -m vshot2 <视频1> <视频2> ... [选项]

示例：
    python -m vshot2 "D:\\Videos\\Show\\*.mp4" --points 5 --out out
"""

from __future__ import annotations

import argparse
import os
import sys
import time


def _expand(patterns: list[str]) -> list[str]:
    """展开通配符与目录，去重保序。

    路径本身存在时按字面量处理：片名里的 `[Example]` 会被 glob 当成
    字符类，直接丢给 glob 会展开成空，导致整个版本被静默跳过。
    """
    import glob

    out: list[str] = []
    seen: set[str] = set()

    def add(full: str) -> None:
        key = os.path.normcase(os.path.abspath(full))
        if key not in seen:
            seen.add(key)
            out.append(full)

    for raw in patterns:
        if os.path.exists(raw):
            matches = [raw]
        else:
            matches = glob.glob(raw)
        for path in matches:
            if os.path.isdir(path):
                for name in sorted(os.listdir(path)):
                    full = os.path.join(path, name)
                    if os.path.isfile(full) and _is_video(full):
                        add(full)
                continue
            if not os.path.isfile(path) or not _is_video(path):
                continue
            add(path)
    return out


VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".ts", ".m2ts", ".webm", ".flv", ".wmv"}


def _is_video(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in VIDEO_EXT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vshot2",
        description="从同一集的多个视频版本里截取同一帧画面",
    )
    parser.add_argument("inputs", nargs="+", help="视频文件、目录或通配符")
    parser.add_argument("-n", "--points", type=int, default=5,
                        help="截几个点（默认 5）")
    parser.add_argument("-o", "--out", default="output",
                        help="输出目录（默认 output）")
    parser.add_argument("-r", "--radius", type=float, default=0.5,
                        help="各版本搜索半径，秒（默认 0.5）")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机种子，固定后每次挑同样的点")
    parser.add_argument("--ref", type=int, default=None,
                        help="指定基准版序号（从 1 开始），默认自动选 25fps SDR")
    parser.add_argument("--no-tonemap", action="store_true",
                        help="HDR 片源不做色调映射，直接导出")
    parser.add_argument("--sdr-nits", type=int, default=100, metavar="N",
                        help="SDR 目标显示亮度，尼特（默认 100；50–300，越大成片越暗）")
    parser.add_argument("--hdr-method", choices=("metadata", "fixed"), default="metadata",
                        help="HDR10 转 SDR 方式：metadata=MPC 元数据 Spline（默认），fixed=MPC 固定值 Hable")
    parser.add_argument("--canvas", default=None,
                        help="统一输出分辨率，如 3840x2160（默认不统一）")
    parser.add_argument("--fill", action="store_true",
                        help="统一分辨率时填满裁边，不留黑边（默认等比补黑边）")
    parser.add_argument("--flat", action="store_true",
                        help="不建 point-* 子文件夹，图平铺、文件名前加 point-NN_ 前缀")
    parser.add_argument("-w", "--workers", type=int, default=1,
                        help="并发数：同时比对/导出几个版本（默认 1 = 串行）")
    parser.add_argument("--list", action="store_true",
                        help="只列出探测到的版本信息，不截图")

    args = parser.parse_args(argv)

    paths = _expand(args.inputs)
    if not paths:
        print("没有找到可用的视频文件", file=sys.stderr)
        return 2

    from . import ffmpeg as ff, pipeline
    from .worker import _hms

    print("共 %d 个版本：" % len(paths))
    infos = []
    for i, p in enumerate(paths, 1):
        try:
            info = ff.probe(p)
        except Exception as exc:            # noqa: BLE001
            print("  %d. %s  [读取失败: %s]" % (i, os.path.basename(p), exc))
            continue
        infos.append((i, p, info))
        print("  %d. %s  %dx%d  %gfps  %.1f 秒  %s" % (
            i, os.path.basename(p), info.width, info.height, info.fps,
            info.duration, "HDR" if info.is_hdr else "SDR"))
    if len(infos) < 1:
        print("没有可用的视频", file=sys.stderr)
        return 2
    if args.list:
        return 0

    ref_index = None
    if args.ref is not None:
        if not 1 <= args.ref <= len(paths):
            print("--ref 超出范围", file=sys.stderr)
            return 2
        ref_index = args.ref - 1

    started = time.time()

    canvas = None
    if args.canvas:
        text = args.canvas.lower().replace("×", "x").replace("*", "x")
        parts = text.replace(",", "x").split("x")
        try:
            canvas = (int(parts[0]), int(parts[1]))
            if canvas[0] <= 0 or canvas[1] <= 0:
                raise ValueError
        except (IndexError, ValueError):
            print("--canvas 要写成 宽x高，例如 3840x2160", file=sys.stderr)
            return 2

    def progress(msg: str, pct: float | None = None) -> None:
        if pct is None:
            print("  " + msg)
        else:
            print("  [%3d%%] %s" % (int(pct * 100), msg))

    try:
        result = pipeline.run(
            paths,
            count=args.points,
            out_dir=args.out,
            radius=args.radius,
            seed=args.seed,
            ref_index=ref_index,
            tonemap=not args.no_tonemap,
            sdr_nits=args.sdr_nits,
            hdr_method=args.hdr_method,
            canvas=canvas,
            keep_bars=not args.fill,
            subfolders=not args.flat,
            workers=max(1, args.workers),
            progress=progress,
        )
    except Exception as exc:                # noqa: BLE001
        print("\n失败：%s" % exc, file=sys.stderr)
        return 1

    elapsed = time.time() - started
    ref = result["reference"]
    ref_fps = ref.info.fps if ref.info else 0.0
    print("\n基准版：%s" % ref.name)
    print("各版本偏移：")
    for v in result["versions"]:
        fps = v.info.fps if getattr(v, "info", None) else ref_fps
        print("  %s  差 %+d 帧  %s%s" % (
            v.name, round(v.offset * (fps or ref_fps or 25.0)),
            "可信" if v.offset_ok else "存疑",
            "  (%s)" % v.offset_detail if v.offset_detail else ""))

    print("\n结果：")
    for point in result["points"]:
        print("  点 %d  @ %s  (帧 %d, 切点强度 %.1f)" % (
            point.index, _hms(point.ref_pts, ms=True),
            pipeline.frame_of(point.ref_pts, ref_fps), point.cut))
        for hit in point.hits:
            mark = "OK " if hit.found else "!! "
            fps = hit.version.info.fps if hit.version.info else 0.0
            where = ("%s  (%s)" % (_hms(hit.pts, ms=True),
                                   pipeline.frame_of(hit.pts, fps))
                     if hit.found else "")
            print("    %s%-52s %-16s 相似度 %.4f  %s%s" % (
                mark, hit.version.name[:52], where, hit.score, hit.status,
                "  [%s]" % hit.note if hit.note else ""))

    print("\n输出 %d 张图到 %s" % (len(result["files"]),
                                  os.path.abspath(result["out_dir"])))
    print("耗时 %.1f 秒" % elapsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
