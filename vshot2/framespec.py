"""帧号输入解析。

帧号输入框支持两种写法：

    12333         只给帧号，截图帧率沿用帧率框里的值
    10000,25      帧号 + 截图帧率，解析后会把帧率同步到帧率框
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# 帧号上限：1 小时 60fps 的视频约 21.6 万帧，留足余量
MAX_FRAME = 10_000_000
# 与界面上的帧率输入框保持一致
MIN_FPS = 0.001
MAX_FPS = 1000.0

_SINGLE = re.compile(r"^\d+$")
_COMBO = re.compile(r"^(\d+)[,，](\d+(?:\.\d+)?)$")
_SPACES = re.compile(r"\s+")


class FrameSpecError(ValueError):
    """帧号非法。"""


@dataclass(frozen=True)
class FrameInput:
    """帧号输入框的解析结果。"""

    frame: int
    fps: float | None = None  # 输入里附带的截图帧率；None 表示没写


def _check_frame(value: int) -> int:
    if value > MAX_FRAME:
        raise FrameSpecError(f"帧号过大（上限 {MAX_FRAME}）")
    return value


def parse_frame_number(text: str) -> int:
    """只接受单个非负整数，用于纯帧号场景。"""
    raw = _SPACES.sub("", text or "")
    if not raw:
        raise FrameSpecError("请填写帧号")
    if not _SINGLE.match(raw):
        raise FrameSpecError("帧号只能是一个非负整数，例如 12333")
    return _check_frame(int(raw))


def parse_frame_input(text: str) -> FrameInput:
    """解析帧号输入框，支持 ``10000,25`` 这种帧号+截图帧率的写法。"""
    raw = _SPACES.sub("", text or "")
    if not raw:
        raise FrameSpecError("请填写帧号")
    match = _COMBO.match(raw)
    if match:
        frame_text, fps_text = match.groups()
        fps = float(fps_text)
        if not MIN_FPS <= fps <= MAX_FPS:
            raise FrameSpecError(f"截图帧率需在 {MIN_FPS} ~ {MAX_FPS:g} 之间")
        return FrameInput(_check_frame(int(frame_text)), fps)
    if not _SINGLE.match(raw):
        raise FrameSpecError("帧号格式：12333 或 12333,25（帧号,截图帧率）")
    return FrameInput(_check_frame(int(raw)))


def describe_frame(frame: int) -> str:
    """给出一句人类可读的说明。"""
    return f"第 {frame} 帧"
