"""后台截图工作线程。

场景是「一批视频各取同一帧」，所以每个视频只需要一次 ffmpeg 调用。
为了吃满多核，导出阶段用线程池并发跑（每个任务是一个独立 ffmpeg 进程），
并发数可在界面上调整。
"""

from __future__ import annotations

import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PySide6.QtCore import QThread, Signal

from . import ffmpeg as ff
from .naming import build_filename, format_fps, resolve_label

DEFAULT_CONCURRENCY = min(8, max(2, (os.cpu_count() or 4)))
CANCELLED_MESSAGE = "已取消"


@dataclass
class JobItem:
    """一个待截图的视频。"""

    path: str
    serial: str
    width: int = 0
    label: str = ""          # 命名标识，空则退回批量命名标识，再空用文件名


@dataclass
class BatchResult:
    video_count: int = 0
    ok: int = 0
    failed: int = 0
    skipped: int = 0
    cancelled_count: int = 0
    errors: list[str] = None  # type: ignore[assignment]
    cancelled: bool = False
    output_dir: str = ""

    def __post_init__(self) -> None:
        if self.errors is None:
            self.errors = []


class ScreenshotWorker(QThread):
    """在后台线程里并发导出多个视频的同一帧。"""

    progressed = Signal(int, int, str)       # 已完成, 总数, 当前动作
    probed = Signal(str, object)             # 视频路径, VideoInfo
    video_done = Signal(str, bool, str)      # 视频路径, 是否成功, 说明
    log = Signal(str)                        # 一行日志
    finished_with = Signal(object)           # BatchResult

    def __init__(
        self,
        items: Iterable[JobItem],
        frame: int,
        fps: float,
        custom_field: str,
        output_dir: str,
        concurrency: int = DEFAULT_CONCURRENCY,
        tonemap: str = ff.TONEMAP_AUTO,
        canvas: tuple[int, int] | None = None,
        keep_bars: bool = True,
        sdr_nits: float = ff.SDR_NITS_DEFAULT,
        hdr_method: str = ff.HDR_METHOD_METADATA,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._items = list(items)
        self._frame = int(frame)
        self._fps = float(fps)
        self._custom = custom_field
        self._output_dir = output_dir
        self._concurrency = max(1, int(concurrency))
        self._tonemap = tonemap if tonemap in ff.TONEMAP_MODES else ff.TONEMAP_AUTO
        self._canvas = (int(canvas[0]), int(canvas[1])) if canvas else None
        self._keep_bars = bool(keep_bars)
        self._sdr_nits = ff.normalize_sdr_nits(sdr_nits)
        self._hdr_method = ff.normalize_hdr_method(hdr_method)
        self._cancelled = False

    # ---------------------------------------------------------------- 控制
    def cancel(self) -> None:
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled

    # ---------------------------------------------------------------- 主流程
    def run(self) -> None:
        result = BatchResult(
            video_count=len(self._items),
            output_dir=self._output_dir,
        )
        fps_text = format_fps(self._fps)
        frame = self._frame

        try:
            Path(self._output_dir).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            result.errors.append(f"无法创建输出目录：{exc}")
            self.finished_with.emit(result)
            return

        total = max(1, len(self._items))
        done = 0
        output_dir = Path(self._output_dir)

        def work(item: JobItem) -> ff.ExtractResult:
            """单个视频：探测 → 导出 → 返回结果。"""
            name = Path(item.path).name
            if self._cancelled:
                return ff.ExtractResult(frame, False, CANCELLED_MESSAGE)

            try:
                info = ff.probe(item.path)
            except Exception as exc:  # noqa: BLE001 - 单文件失败不影响整体
                self.log.emit(f"✗ {name}：无法解析视频（{exc}）")
                return ff.ExtractResult(frame, False, f"无法解析视频（{exc}）")

            self.probed.emit(item.path, info)

            destination = output_dir / build_filename(
                item.serial, frame, fps_text,
                resolve_label(item.label, self._custom, item.path),
            )
            if destination.exists() and destination.stat().st_size > 0:
                self.log.emit(f"· {name}：目标已存在，跳过")
                return ff.ExtractResult(frame, True, "已存在，跳过")

            crop = None
            if self._canvas is not None and not self._keep_bars:
                # 只有「裁黑边」才需要先去掉片源自带黑边，好让画面放大铺满画布。
                # 「补黑边」保留整帧原样，不探测、不裁剪：只把整帧等比缩放后
                # 放进画布（如 3840x1920 的片源放进 3840x2160 → 上下各补 120px），
                # 绝不能拿别的时间点的暗场画面当依据去裁当前帧。
                # 探测只在要截取的那一帧附近做；失败则按整帧缩放。
                try:
                    crop = ff.probe_crop(info, at=frame / self._fps)
                except Exception:  # noqa: BLE001
                    crop = None
            outcome = ff.extract_frame_with_retry(
                info, frame, destination, seek_fps=self._fps,
                tonemap=self._tonemap, canvas=self._canvas, crop=crop,
                keep_bars=self._keep_bars, sdr_nits=self._sdr_nits,
                hdr_method=self._hdr_method,
            )
            if outcome.ok:
                note = f"（{outcome.message}）" if outcome.message else ""
                color = f" [{info.color_text}]" if info.is_hdr else ""
                self.log.emit(f"✓ {name}{color} → {destination.name}{note}")
            else:
                self.log.emit(f"✗ {name}：{outcome.message}")
            return outcome

        executor = ThreadPoolExecutor(
            max_workers=self._concurrency, thread_name_prefix="vshot"
        )
        futures = {executor.submit(work, item): item for item in self._items}
        try:
            pending = set(futures)
            while pending and not self._cancelled:
                finished, pending = wait(pending, timeout=0.2,
                                         return_when=FIRST_COMPLETED)
                for future in finished:
                    item = futures[future]
                    done += 1
                    try:
                        res = future.result()
                    except Exception as exc:  # noqa: BLE001
                        message = f"{Path(item.path).name}：{exc}"
                        self.log.emit(f"✗ {message}")
                        result.errors.append(message)
                        result.failed += 1
                        self.video_done.emit(item.path, False, str(exc))
                    else:
                        if res.ok:
                            result.ok += 1
                            if res.message:
                                result.skipped += 1
                        elif res.message == CANCELLED_MESSAGE:
                            result.cancelled_count += 1
                        else:
                            result.failed += 1
                            if res.message:
                                result.errors.append(
                                    f"{Path(item.path).name}：{res.message}"
                                )
                        self.video_done.emit(item.path, res.ok, res.message)
                    self.progressed.emit(done, total, f"{done}/{total}")
        finally:
            if self._cancelled:
                result.cancelled = True
                # 已经在跑的任务无法中断（每个任务只是一次 ffmpeg 调用，很快），
                # 等它们结束再退出，避免线程池里的回调访问已销毁的对象。
                executor.shutdown(wait=True, cancel_futures=True)
            else:
                executor.shutdown(wait=True)

        self.finished_with.emit(result)


class ProbeWorker(QThread):
    """后台逐个探测视频信息，避免界面卡顿。"""

    probed = Signal(str, object)   # 视频路径, VideoInfo
    failed = Signal(str, str)      # 视频路径, 错误信息
    done = Signal()

    def __init__(self, paths: Iterable[str], parent=None) -> None:
        super().__init__(parent)
        self._paths = list(paths)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        for path in self._paths:
            if self._cancelled:
                break
            try:
                info = ff.probe(path)
            except Exception as exc:  # noqa: BLE001
                self.failed.emit(path, str(exc))
                continue
            self.probed.emit(path, info)
        self.done.emit()


def open_directory(path: str) -> None:
    """在资源管理器中打开输出目录。"""
    try:
        if os.name == "nt":
            os.startfile(path)  # type: ignore[attr-defined]
    except OSError:
        pass
