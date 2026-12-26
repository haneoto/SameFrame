"""文件名规则：``序号_帧号,截图帧率_命名标识.png``。

例如 10 个文件中的第 1 个、第 12333 帧、25fps、命名标识「版本1」：

    01_12333,25_版本1.png

命名标识的取法：先看这一行自己填的，再退回批量命名标识，
都没有就用视频文件名（不含扩展名）。
"""

from __future__ import annotations

import os
import re

# Windows 文件名非法字符
_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def serial_width(count: int) -> int:
    """序号补零宽度：按列表最大序号的位数，至少 2 位。"""
    return max(2, len(str(max(1, count))))


def format_serial(index: int, width: int) -> str:
    """把 1 起始的序号格式化成补零字符串。"""
    return str(index).zfill(width)


def format_fps(fps: float) -> str:
    """帧率文本：25 -> "25"，23.976 -> "23.976"。"""
    if fps is None or fps <= 0:
        return "0"
    text = f"{fps:.3f}".rstrip("0").rstrip(".")
    return text or "0"


def sanitize_field(text: str) -> str:
    """清理命名标识里的非法字符，去掉首尾空白与点。"""
    cleaned = _ILLEGAL.sub("_", (text or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" .")


def file_stem(path: str) -> str:
    """视频文件名（不含扩展名），作为命名标识的兜底。"""
    return os.path.splitext(os.path.basename(path or ""))[0]


def resolve_label(row_label: str, batch_label: str, path: str) -> str:
    """这一行最终用的命名标识。

    自己填的优先；没填用批量命名标识；再没有就用视频文件名。
    返回值已经清理过非法字符，可以直接进文件名。
    """
    for candidate in (row_label, batch_label):
        cleaned = sanitize_field(candidate)
        if cleaned:
            return cleaned
    return sanitize_field(file_stem(path)) or "unnamed"


def point_prefix(index: int) -> str:
    """取点前缀：`point-01`。

    建子文件夹时它是文件夹名的开头，不建子文件夹时它顶到文件名最前面，
    两种情况下同一个点的图都排在相邻的位置。
    """
    return "point-%02d" % index


def export_filename(index: int, frame: int, fps_text: str, label: str,
                    subfolders: bool = True) -> str:
    """模式 A 导出的图片文件名。

    建子文件夹时文件名里不带点号（文件夹名已经说明了是哪个点）；
    平铺时在前面补 `point-01_`，这样同一个点的各版本仍然挨在一起。
    """
    label = sanitize_field(label) or "unnamed"
    if subfolders:
        return "%s_%d,%s.png" % (label, frame, fps_text)
    return "%s_%s_%d,%s.png" % (point_prefix(index), label, frame, fps_text)


def build_filename(serial: str, frame: int, fps_text: str, label: str = "") -> str:
    """拼接截图文件名。"""
    base = f"{serial}_{frame},{fps_text}"
    if label:
        base = f"{base}_{label}"
    if base.split(".")[0].upper() in _RESERVED:
        base = f"_{base}"
    return f"{base}.png"


def build_preview(serial: str, frame: int, fps_text: str, label: str) -> str:
    """命名预览（与 build_filename 完全一致）。"""
    return build_filename(serial, frame, fps_text, label)
