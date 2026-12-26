"""用户设置的读写。

优先写入注册表（Windows 的默认行为）；若当前环境不允许写注册表
（受限账户、组策略、便携运行），依次回退到 LOCALAPPDATA 和程序目录下的 ini 文件。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QByteArray, QSettings

from .config import DEFAULT_FPS, ORG_NAME, APP_NAME
from .ffmpeg import (HDR_METHOD_METADATA, SDR_NITS_DEFAULT, TONEMAP_MODES,
                     normalize_hdr_method, normalize_sdr_nits)

INI_NAME = "SameFrame.ini"


def _forced_ini() -> Path | None:
    """SAMEFRAME_INI 指定后，只读写这个 ini 文件，不碰注册表。

    给自动化测试和绿色便携运行用：设了它就不会污染用户真正的设置。
    """
    raw = os.environ.get("SAMEFRAME_INI", "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


@dataclass
class Settings:
    frame_spec: str = "0"
    fps: float = DEFAULT_FPS
    custom_field: str = ""
    output_dir: str = ""
    open_when_done: bool = False
    concurrency: int = 0
    tonemap: str = "auto"
    # 模式 B 的「统一输出尺寸」：与模式 A 同一套画布选项（默认同样开启）
    modeb_canvas: bool = True
    modeb_canvas_size: list[int] = field(default_factory=lambda: [3840, 2160])
    modeb_keep_bars: bool = True
    # SDR 目标显示亮度（尼特）：默认 100，越大成片越暗、越小越亮；50–300
    modeb_sdr_nits: int = SDR_NITS_DEFAULT
    # 模式 B 的 HDR10 转换方式：metadata=MPC 元数据 Spline，fixed=MPC 固定值 Hable
    modeb_hdr_method: str = HDR_METHOD_METADATA
    recursive: bool = True
    last_input_dir: str = ""
    visible_columns: list[int] = field(default_factory=list)
    column_order: list[int] = field(default_factory=list)
    name_width_locked: bool = False
    name_width: int = 0
    geometry: QByteArray = field(default_factory=QByteArray)
    # 模式 A 的设置
    modea_count: int = 3
    modea_random: bool = True
    modea_manual: str = ""
    modea_output: str = ""
    # 「命名标识」：{视频路径: 标识}，没填的版本导出时用视频文件名
    modea_labels: dict[str, str] = field(default_factory=dict)
    # 模式 B 的「命名标识」：{视频路径: 标识}，空则退回批量标识，再空用文件名
    modeb_labels: dict[str, str] = field(default_factory=dict)
    # 「查找半径」：以预测位置为中心、前后各查多宽（秒）
    modea_radius: float = 0.5
    # 「并发数」：同时比对、导出几个版本（0 = 用默认值）
    modea_workers: int = 0
    # 模式 A 的 HDR 色调映射开关（True=自动映射，False=按原始色值导出）
    tonemap_auto: bool = True
    # 模式 A 的 SDR 目标显示亮度（尼特），默认 100，越大成片越暗、越小越亮
    modea_sdr_nits: int = SDR_NITS_DEFAULT
    # 模式 A 的 HDR10 转换方式：metadata=MPC 元数据 Spline，fixed=MPC 固定值 Hable
    modea_hdr_method: str = HDR_METHOD_METADATA
    # 「模拟 4K 截屏」：所有版本统一到同一画布尺寸（默认开，配合下面的补黑边）
    modea_canvas: bool = True
    modea_canvas_size: list[int] = field(default_factory=lambda: [3840, 2160])
    # True = 统一补黑边（模拟截屏效果），False = 裁去黑边
    modea_keep_bars: bool = True
    # 导出时是否给每个时间点建 `point-*` 子文件夹（否则图平铺、名前加前缀）
    modea_subfolders: bool = True
    # 窗口置顶（两种模式共用，勾选状态随窗口一起记住）
    always_on_top: bool = False
    # 深色主题开关
    dark_theme: bool = False
    active_tab: int = 0


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _candidates() -> list[QSettings]:
    forced = _forced_ini()
    if forced is not None:
        forced.parent.mkdir(parents=True, exist_ok=True)
        return [QSettings(str(forced), QSettings.IniFormat)]
    stores = [QSettings(ORG_NAME, APP_NAME)]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        stores.append(
            QSettings(str(Path(local) / APP_NAME / INI_NAME), QSettings.IniFormat)
        )
    stores.append(QSettings(str(_base_dir() / INI_NAME), QSettings.IniFormat))
    return stores


def _writable(store: QSettings) -> bool:
    store.setValue("meta/writable", 1)
    store.sync()
    ok = store.status() == QSettings.Status.NoError
    if ok:
        store.remove("meta/writable")
        store.sync()
    return ok


def _read_store() -> QSettings:
    """优先读可写的存储，保证读写落在同一处。"""
    stores = _candidates()
    for store in stores:
        if _writable(store):
            return store
    for store in stores:
        if store.allKeys():
            return store
    return stores[0]


def _as_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_int_list(value) -> list[int]:
    """把 "0,1,3" 这样的串解析成去重后的整数列表，保持原顺序。"""
    if value is None:
        return []
    seen: list[int] = []
    for part in str(value).replace(";", ",").split(","):
        part = part.strip()
        if part.isdigit() and int(part) not in seen:
            seen.append(int(part))
    return seen


def _as_int_pair(value, default: list[int]) -> list[int]:
    """把 [3840, 2160] / "3840x2160" / "3840,2160" 解析成两个正整数。

    画布尺寸读坏了会让导出滤镜拼出非法参数，所以这里严格兜底。
    """
    items: list[int] = []
    if isinstance(value, (list, tuple)):
        items = [int(v) for v in value if str(v).strip().lstrip("-").isdigit()]
    elif value is not None:
        text = str(value).replace("x", ",").replace("X", ",").replace("×", ",")
        items = [int(p) for p in text.replace(";", ",").split(",")
                 if p.strip().isdigit()]
    if len(items) >= 2 and items[0] > 0 and items[1] > 0:
        return [items[0], items[1]]
    return list(default)


def _parse_label_map(value) -> dict[str, str]:
    """把「路径=标识」的多行文本解析成 {路径: 标识}。

    路径里可能有 `=`，所以只按**第一个**等号切分。
    """
    result: dict[str, str] = {}
    if value is None:
        return result
    if isinstance(value, dict):
        items = value.items()
    else:
        items = []
        for line in str(value).replace("\r", "\n").split("\n"):
            if "=" not in line:
                continue
            key, _, label = line.partition("=")
            items.append((key, label))
    for key, label in items:
        key = str(key).strip()
        label = str(label).strip()
        if key and label:
            result[key] = label
    return result


def _format_label_map(labels: dict[str, str] | None) -> str:
    """{路径: 标识} 写成每行「路径=标识」。"""
    if not labels:
        return ""
    return "\n".join(f"{path}={label}" for path, label in labels.items()
                     if path and label)


def load_settings() -> Settings:
    store = _read_store()
    data = Settings()
    data.frame_spec = str(store.value("frames/spec", data.frame_spec) or data.frame_spec)
    try:
        data.fps = float(store.value("frames/fps", data.fps))
    except (TypeError, ValueError):
        data.fps = DEFAULT_FPS
    data.custom_field = str(store.value("frames/custom", "") or "")
    data.output_dir = str(store.value("output/dir", "") or "")
    data.open_when_done = _as_bool(store.value("output/open_when_done"), False)
    try:
        data.concurrency = int(store.value("output/concurrency", 0) or 0)
    except (TypeError, ValueError):
        data.concurrency = 0
    if data.concurrency < 0:
        data.concurrency = 0
    tonemap = str(store.value("output/tonemap", data.tonemap) or data.tonemap)
    data.tonemap = tonemap if tonemap in TONEMAP_MODES else "auto"
    data.modeb_canvas = _as_bool(store.value("modeb/canvas"), True)
    data.modeb_canvas_size = _as_int_pair(
        store.value("modeb/canvas_size"), [3840, 2160])
    data.modeb_keep_bars = _as_bool(store.value("modeb/keep_bars"), True)
    data.modeb_sdr_nits = int(round(normalize_sdr_nits(
        store.value("modeb/sdr_nits", SDR_NITS_DEFAULT))))
    data.modeb_hdr_method = normalize_hdr_method(
        store.value("modeb/hdr_method", HDR_METHOD_METADATA))
    data.recursive = _as_bool(store.value("input/recursive"), True)
    data.last_input_dir = str(store.value("input/last_dir", "") or "")
    data.visible_columns = _parse_int_list(store.value("view/columns"))
    data.column_order = _parse_int_list(store.value("view/column_order"))
    data.name_width_locked = _as_bool(store.value("view/name_width_locked"), False)
    data.name_width = _as_int(store.value("view/name_width"), 0)
    data.modea_count = _as_int(store.value("modea/count"), 3) or 3
    data.modea_random = _as_bool(store.value("modea/random"), True)
    data.modea_manual = str(store.value("modea/manual", "") or "")
    data.modea_output = str(store.value("modea/output", "") or "")
    data.modea_labels = _parse_label_map(store.value("modea/labels"))
    data.modeb_labels = _parse_label_map(store.value("modeb/labels"))
    data.modea_radius = _as_float(store.value("modea/radius"), 0.5)
    data.modea_workers = _as_int(store.value("modea/workers"), 0)
    if data.modea_workers < 0:
        data.modea_workers = 0
    data.tonemap_auto = _as_bool(store.value("modea/tonemap_auto"), True)
    data.modea_canvas = _as_bool(store.value("modea/canvas"), True)
    data.modea_canvas_size = _as_int_pair(
        store.value("modea/canvas_size"), [3840, 2160])
    data.modea_keep_bars = _as_bool(store.value("modea/keep_bars"), True)
    data.modea_sdr_nits = int(round(normalize_sdr_nits(
        store.value("modea/sdr_nits", SDR_NITS_DEFAULT))))
    data.modea_hdr_method = normalize_hdr_method(
        store.value("modea/hdr_method", HDR_METHOD_METADATA))
    data.modea_subfolders = _as_bool(store.value("modea/subfolders"), True)
    data.always_on_top = _as_bool(store.value("window/always_on_top"), False)
    data.dark_theme = _as_bool(store.value("window/dark_theme"), False)
    data.active_tab = _as_int(store.value("view/active_tab"), 0)
    geometry = store.value("window/geometry")
    if isinstance(geometry, QByteArray) and not geometry.isEmpty():
        data.geometry = geometry
    return data


def save_settings(data: Settings) -> None:
    for store in _candidates():
        if not _writable(store):
            continue
        store.setValue("frames/spec", data.frame_spec)
        store.setValue("frames/fps", data.fps)
        store.setValue("frames/custom", data.custom_field)
        store.setValue("output/dir", data.output_dir)
        store.setValue("output/open_when_done", data.open_when_done)
        store.setValue("output/concurrency", data.concurrency)
        store.setValue("output/tonemap", data.tonemap)
        store.setValue("modeb/canvas", data.modeb_canvas)
        store.setValue("modeb/canvas_size", list(data.modeb_canvas_size or (3840, 2160)))
        store.setValue("modeb/keep_bars", data.modeb_keep_bars)
        store.setValue("modeb/sdr_nits", data.modeb_sdr_nits)
        store.setValue("modeb/hdr_method", normalize_hdr_method(data.modeb_hdr_method))
        store.setValue("input/recursive", data.recursive)
        store.setValue("input/last_dir", data.last_input_dir)
        store.setValue(
            "view/columns",
            ",".join(str(c) for c in data.visible_columns) if data.visible_columns else "",
        )
        store.setValue(
            "view/column_order",
            ",".join(str(c) for c in data.column_order) if data.column_order else "",
        )
        store.setValue("view/name_width_locked", data.name_width_locked)
        store.setValue("view/name_width", data.name_width)
        store.setValue("modea/count", data.modea_count)
        store.setValue("modea/random", data.modea_random)
        store.setValue("modea/manual", data.modea_manual)
        store.setValue("modea/output", data.modea_output)
        store.setValue("modea/labels", _format_label_map(data.modea_labels))
        store.setValue("modeb/labels", _format_label_map(data.modeb_labels))
        store.setValue("modea/radius", data.modea_radius)
        store.setValue("modea/workers", data.modea_workers)
        store.setValue("modea/tonemap_auto", data.tonemap_auto)
        store.setValue("modea/canvas", data.modea_canvas)
        store.setValue("modea/canvas_size", list(data.modea_canvas_size or (3840, 2160)))
        store.setValue("modea/keep_bars", data.modea_keep_bars)
        store.setValue("modea/sdr_nits", data.modea_sdr_nits)
        store.setValue("modea/hdr_method", normalize_hdr_method(data.modea_hdr_method))
        store.setValue("modea/subfolders", data.modea_subfolders)
        store.setValue("window/always_on_top", data.always_on_top)
        store.setValue("window/dark_theme", data.dark_theme)
        store.setValue("view/active_tab", data.active_tab)
        if not data.geometry.isEmpty():
            store.setValue("window/geometry", data.geometry)
        store.sync()
        if store.status() == QSettings.Status.NoError:
            return
