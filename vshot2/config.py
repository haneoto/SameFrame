"""全局常量与路径收集工具。"""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "SameFrame"
APP_NAME_CN = "视频批量截图工具"
APP_TAGLINE = "批量截取多个视频的同一帧"
ORG_NAME = "SameFrame"
APP_ID = "SameFrame.VideoBatchScreenshot"

# 版本号：界面显示用 APP_VERSION，exe 文件属性用 APP_VERSION_TUPLE（四段数字）。
APP_VERSION = "2.1"
APP_VERSION_TUPLE = (2, 1, 0, 0)

# 常见视频容器/封装格式（小写，含点）
VIDEO_EXTENSIONS = frozenset(
    {
        ".mp4", ".m4v", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm",
        ".f4v", ".mpg", ".mpeg", ".m2v", ".m1v", ".ts", ".m2ts", ".mts",
        ".tp", ".trp", ".rm", ".rmvb", ".3gp", ".3g2", ".vob", ".ogv",
        ".asf", ".divx", ".xvid", ".mxf", ".dv", ".amv", ".wtv", ".nut",
        ".y4m", ".ivf", ".h264", ".h265", ".hevc", ".m2p", ".mpe", ".mpv",
    }
)

DEFAULT_FPS = 25.0
# 截图帧率的档位：上下键按这些常见帧率跳，含 23.976 / 29.97 / 59.94 这类 NTSC 值。
# 其他帧率（15、48、120 等）直接键入即可，框本身不限档位。
FPS_PRESETS = (
    23.976,
    24.0,
    25.0,
    29.97,
    30.0,
    50.0,
    59.94,
    60.0,
)
SCAN_LIMIT = 20000  # 单次拖入文件夹时最多扫描的视频数量

# 「统一输出尺寸」的可选目标尺寸（不勾选就是不统一，所以列表里不放「不统一」）
CANVAS_CHOICES = (
    ("3840×2160", (3840, 2160)),
    ("2560×1440", (2560, 1440)),
    ("1920×1080", (1920, 1080)),
)

# 目标尺寸与画面比例不符时：False = 裁黑边，True = 补黑边（模式A、模式B 共用）
FIT_CHOICES = (
    ("裁黑边", False),
    ("补黑边（模拟截屏）", True),
)


def is_video_file(path: str | os.PathLike[str]) -> bool:
    """按扩展名判断是否为视频文件。"""
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def collect_videos(raw_paths, recursive: bool = True) -> tuple[list[str], list[str]]:
    """把文件/文件夹路径展开成视频文件列表。

    返回 ``(视频列表, 被忽略的条目列表)``；文件夹会按扩展名过滤，
    非视频文件不会进入列表。
    """
    videos: list[str] = []
    ignored: list[str] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        key = os.path.normcase(os.path.abspath(str(path)))
        if key in seen:
            return
        seen.add(key)
        videos.append(str(path))

    for raw in raw_paths:
        text = str(raw).strip().strip('"').strip("'").strip()
        if not text:
            continue
        path = Path(text)
        try:
            if path.is_dir():
                pattern = "**/*" if recursive else "*"
                for child in path.glob(pattern):
                    if len(videos) >= SCAN_LIMIT:
                        break
                    if child.is_file() and is_video_file(child):
                        add(child)
            elif path.is_file():
                if is_video_file(path):
                    add(path)
                else:
                    ignored.append(str(path))
            else:
                ignored.append(text)
        except OSError:
            ignored.append(text)
    return videos, ignored


def split_path_text(text: str) -> list[str]:
    """把用户输入的路径文本拆成若干路径（支持分号、换行、引号）。"""
    text = (text or "").strip()
    if not text:
        return []
    # 整段就是一个存在的路径时直接返回（避免带空格的路径被拆坏）
    single = text.strip().strip('"').strip("'")
    if os.path.exists(single):
        return [single]
    parts: list[str] = []
    buffer = ""
    for ch in text:
        if ch in ";；\n\r":
            parts.append(buffer)
            buffer = ""
        else:
            buffer += ch
    parts.append(buffer)
    result = []
    for part in parts:
        part = part.strip().strip('"').strip("'").strip()
        if part:
            result.append(part)
    return result
