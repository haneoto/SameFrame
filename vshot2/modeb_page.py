"""模式B选项卡：批量截取多个视频的同一帧（原有功能）。

这个页面就是原来 SameFrame 的全部界面逻辑，只是从 QMainWindow 变成了一个
普通 QWidget，由外层 MainWindow（外壳 + 选项卡）承载。
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import ffmpeg as ff
from .appconfig import Settings, save_settings
from .config import (
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    CANVAS_CHOICES,
    DEFAULT_FPS,
    FIT_CHOICES,
    FPS_PRESETS,
    VIDEO_EXTENSIONS,
    collect_videos,
    split_path_text,
)
from .framespec import FrameSpecError, parse_frame_input
from .naming import (
    build_filename, format_fps, resolve_label, sanitize_field, serial_width,
)
from .batch import (
    DEFAULT_CONCURRENCY,
    BatchResult,
    JobItem,
    ProbeWorker,
    ScreenshotWorker,
    open_directory,
)

COLUMNS = [
    "序号", "文件名", "动态范围", "分辨率", "编码", "位深", "帧率", "时长", "总帧数", "路径",
    "命名标识",
]
(COL_SERIAL, COL_NAME, COL_COLOR, COL_RES, COL_CODEC,
 COL_DEPTH, COL_FPS, COL_DUR, COL_FRAMES, COL_PATH, COL_LABEL) = range(len(COLUMNS))

# 默认显示的列（路径默认隐藏，避免表格太挤；可从表头菜单打开）
DEFAULT_VISIBLE = [
    COL_SERIAL, COL_NAME, COL_COLOR, COL_RES, COL_CODEC, COL_DEPTH,
    COL_FPS, COL_DUR, COL_FRAMES, COL_LABEL,
]

# 各列初始宽度
COLUMN_WIDTHS = {
    COL_SERIAL: 60, COL_NAME: 220, COL_COLOR: 96, COL_RES: 96,
    COL_CODEC: 76, COL_DEPTH: 68, COL_FPS: 68, COL_DUR: 84,
    COL_FRAMES: 76, COL_PATH: 260, COL_LABEL: 160,
}

LEFT_ALIGNED = {COL_NAME, COL_PATH, COL_LABEL}

TONEMAP_CHOICES = (
    ("自动", ff.TONEMAP_AUTO),
    ("关闭", ff.TONEMAP_OFF),
)


class FpsSpinBox(QDoubleSpinBox):
    """帧率输入框：上下键在常见帧率档位之间跳（含 23.976 / 29.97 / 59.94）。"""

    def textFromValue(self, value: float) -> str:  # noqa: N802
        # 29.970 显示成 29.97，24.000 显示成 24
        return format_fps(value)

    def valueFromText(self, text: str) -> float:  # noqa: N802
        cleaned = (text or "").strip().replace("，", ".").replace(",", ".")
        try:
            return float(cleaned)
        except ValueError:
            return self.value()

    def stepBy(self, steps: int) -> None:  # noqa: N802
        value = self.value()
        on_preset = any(abs(value - preset) < 1e-6 for preset in FPS_PRESETS)
        if on_preset:
            # 在档位上：跳到相邻档位；已经是最低/最高档就停住
            if steps > 0:
                for preset in FPS_PRESETS:
                    if preset > value + 1e-6:
                        self.setValue(preset)
                        return
                return
            if steps < 0:
                for preset in reversed(FPS_PRESETS):
                    if preset < value - 1e-6:
                        self.setValue(preset)
                        return
                return
        # 不在档位上（用户自己输入的值）按普通步长走
        super().stepBy(steps)


class ModeBPage(QWidget):
    def __init__(self, settings: Settings, parent=None) -> None:
        super().__init__(parent)
        self.settings: Settings = settings
        self._paths: list[str] = []
        self._info: dict[str, ff.VideoInfo] = {}
        self._probe_worker: ProbeWorker | None = None
        self._worker: ScreenshotWorker | None = None
        self._closing = False
        self._subtitle = ""
        self._syncing_fps = False
        self._name_width_locked = False
        self._setting_name_width = False
        self._autofit_done = False
        # 「命名标识」按路径记：{normcase(abspath): 标识}，空串表示用批量标识
        self._labels: dict[str, str] = {
            os.path.normcase(os.path.abspath(p)): label
            for p, label in (self.settings.modeb_labels or {}).items()
        }
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(150)
        self._preview_timer.timeout.connect(self._refresh_preview)

        self._settings_timer = QTimer(self)
        self._settings_timer.setSingleShot(True)
        self._settings_timer.setInterval(600)
        self._settings_timer.timeout.connect(self._persist_settings)

        self.setAcceptDrops(True)
        self._build_ui()
        self._build_menu()
        self._restore_state()
        self._refresh_preview()
        self._check_tools()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        splitter = QSplitter(Qt.Vertical, self)
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)

        # ---- 文件列表
        list_box = QGroupBox("视频文件列表", splitter)
        list_layout = QVBoxLayout(list_box)
        list_layout.setContentsMargins(12, 8, 12, 10)
        list_layout.setSpacing(6)

        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.path_input = QLineEdit(list_box)
        self.path_input.setPlaceholderText("粘贴视频或文件夹路径，多个用分号分隔")
        self.path_input.setClearButtonEnabled(True)
        self.path_input.returnPressed.connect(self._on_path_input_enter)
        input_row.addWidget(self.path_input, 1)

        self.add_input_btn = QPushButton("添加", list_box)
        self.add_input_btn.setToolTip("添加输入框里的路径（Enter）")
        self.add_input_btn.clicked.connect(self._on_path_input_enter)
        input_row.addWidget(self.add_input_btn)
        list_layout.addLayout(input_row)

        button_row = QHBoxLayout()
        button_row.setSpacing(6)
        self.add_files_btn = QPushButton("添加文件…", list_box)
        self.add_files_btn.clicked.connect(self._choose_files)
        self.add_folder_btn = QPushButton("添加文件夹…", list_box)
        self.add_folder_btn.clicked.connect(self._choose_folder)
        self.remove_btn = QPushButton("移除选中", list_box)
        self.remove_btn.clicked.connect(self._remove_selected)
        self.clear_btn = QPushButton("清空列表", list_box)
        self.clear_btn.clicked.connect(self._clear_list)

        for btn in (self.add_files_btn, self.add_folder_btn, self.remove_btn, self.clear_btn):
            button_row.addWidget(btn)
        button_row.addStretch(1)

        self.count_label = QLabel("共 0 个文件", list_box)
        self.count_label.setObjectName("count")
        button_row.addWidget(self.count_label)
        list_layout.addLayout(button_row)

        self.table = QTableWidget(0, len(COLUMNS), list_box)
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        self.table.setAlternatingRowColors(False)
        # 排序自己实现：按底层列表重排，序号随之重排，数值列按数值比大小
        self.table.setSortingEnabled(False)
        self.table.setWordWrap(False)
        header = self.table.horizontalHeader()
        # 所有列都可以拖动边界；多余宽度由 _autofit_name_column 补给文件名列
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(False)
        header.setHighlightSections(False)
        # 列可以拖动互换位置，顺序会被记住
        header.setSectionsMovable(True)
        header.setSectionsClickable(False)
        header.sectionMoved.connect(self._on_section_moved)
        header.sectionResized.connect(self._on_section_resized)
        header.setContextMenuPolicy(Qt.CustomContextMenu)
        header.customContextMenuRequested.connect(self._show_header_menu)
        # 初始化列宽时不能触发「用户手动拖过」的判定
        self._setting_name_width = True
        try:
            for col, width in COLUMN_WIDTHS.items():
                self.table.setColumnWidth(col, width)
        finally:
            self._setting_name_width = False
        for col in range(len(COLUMNS)):
            item = self.table.horizontalHeaderItem(col)
            if item is not None:
                align = Qt.AlignLeft if col in LEFT_ALIGNED else Qt.AlignHCenter
                item.setTextAlignment(align | Qt.AlignVCenter)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_table_menu)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.itemChanged.connect(self._on_item_changed)
        list_layout.addWidget(self.table, 1)
        self.table.installEventFilter(self)
        self._apply_visible_columns()
        self._apply_column_order()

        remove_action = QAction("移除选中", self.table)
        remove_action.setShortcut(QKeySequence.Delete)
        remove_action.triggered.connect(self._remove_selected)
        self._remove_action = remove_action
        self.table.addAction(remove_action)

        splitter.addWidget(list_box)

        # ---- 设置
        settings_box = QGroupBox("截图设置", splitter)
        form = QGridLayout(settings_box)
        form.setContentsMargins(12, 4, 12, 6)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)
        form.setColumnStretch(1, 1)

        # 行 0：帧号 / 截图帧率 / 并发数 / 批量命名标识
        form.addWidget(QLabel("帧号", settings_box), 0, 0)
        row0 = QHBoxLayout()
        row0.setSpacing(8)
        self.frame_edit = QLineEdit(self.settings.frame_spec, settings_box)
        self.frame_edit.setPlaceholderText("12333 或 12333,25")
        self.frame_edit.setToolTip("只填帧号即可；写成「帧号,截图帧率」可顺带带出帧率，如 10000,25")
        self.frame_edit.setFixedWidth(120)
        self.frame_edit.textChanged.connect(self._on_frame_text_changed)
        row0.addWidget(self.frame_edit)

        row0.addSpacing(8)
        row0.addWidget(QLabel("截图帧率", settings_box))
        self.fps_spin = FpsSpinBox(settings_box)
        self.fps_spin.setRange(0.001, 1000.0)
        self.fps_spin.setDecimals(3)
        self.fps_spin.setSingleStep(1.0)
        self.fps_spin.setValue(self.settings.fps or DEFAULT_FPS)
        self.fps_spin.setFixedWidth(96)
        self.fps_spin.setToolTip(
            "帧号 ÷ 截图帧率 = 取帧时间。\n"
            "上下键切换常用档位：23.976 / 24 / 25 / 29.97 / 30 / 50 / 59.94 / 60"
        )
        self.fps_spin.valueChanged.connect(self._schedule_preview)
        row0.addWidget(self.fps_spin)

        row0.addSpacing(12)
        row0.addWidget(QLabel("并发数", settings_box))
        self.concurrency_spin = QSpinBox(settings_box)
        self.concurrency_spin.setRange(1, 32)
        self.concurrency_spin.setValue(
            self.settings.concurrency or DEFAULT_CONCURRENCY
        )
        self.concurrency_spin.setToolTip("同时截图的视频数量")
        self.concurrency_spin.setFixedWidth(52)
        row0.addWidget(self.concurrency_spin)

        row0.addSpacing(12)
        row0.addWidget(QLabel("批量命名标识", settings_box))
        self.custom_edit = QLineEdit(self.settings.custom_field, settings_box)
        self.custom_edit.setMinimumWidth(140)
        self.custom_edit.setPlaceholderText("留空则用视频文件名；单个文件可在右侧「命名标识」列覆盖")
        self.custom_edit.setToolTip(
            "所有视频共用的命名标识。列表里某个文件填了「命名标识」就以它为准，都留空则用视频文件名。"
        )
        self.custom_edit.textChanged.connect(self._schedule_preview)
        row0.addWidget(self.custom_edit, 1)
        form.addLayout(row0, 0, 1)

        # 行 1：HDR 色调映射 / HDR10 映射 / SDR 亮度
        form.addWidget(QLabel("HDR 色调映射", settings_box), 1, 0)
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.tonemap_combo = QComboBox(settings_box)
        for label, value in TONEMAP_CHOICES:
            self.tonemap_combo.addItem(label, value)
        index = self.tonemap_combo.findData(self.settings.tonemap)
        self.tonemap_combo.setCurrentIndex(index if index >= 0 else 0)
        self.tonemap_combo.setToolTip(
            "自动：检测到 HDR10/HLG/Dolby Vision 时映射到 SDR\n"
            "关闭：按原始色值导出，HDR 画面会发灰发暗"
        )
        self.tonemap_combo.setFixedWidth(112)
        row1.addWidget(self.tonemap_combo)

        # HDR10 转换方式：对齐 MPC VR 的「方式」下拉，目前提供元数据与固定值
        row1.addSpacing(12)
        row1.addWidget(QLabel("HDR10 映射", settings_box))
        self.hdr_method_combo = QComboBox(settings_box)
        self.hdr_method_combo.addItem("元数据 (Spline)", ff.HDR_METHOD_METADATA)
        self.hdr_method_combo.addItem("固定值 (Hable)", ff.HDR_METHOD_FIXED)
        wanted = ff.normalize_hdr_method(self.settings.modeb_hdr_method)
        index = next((i for i in range(self.hdr_method_combo.count())
                      if self.hdr_method_combo.itemData(i) == wanted), 0)
        self.hdr_method_combo.setCurrentIndex(index)
        self.hdr_method_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.hdr_method_combo.setMinimumWidth(self.hdr_method_combo.sizeHint().width())
        self.hdr_method_combo.setToolTip(
            "仅 HDR10（PQ）导出生效，对应 MPC VR 的 SDR 转换方式：\n"
            "元数据 (Spline)：按文件 MaxCLL / mastering 峰值动态压高光\n"
            "固定值 (Hable)：固定 Hable 曲线，不看元数据或内容亮度；通常更暗\n"
            "实测值未实现；HLG、Dolby Vision、关闭映射时不走这里")
        row1.addWidget(self.hdr_method_combo)

        # SDR 亮度：对应 PotPlayer / MPC 的「SDR 亮度（尼特）」，数值越大成片越暗
        row1.addSpacing(12)
        row1.addWidget(QLabel("SDR 亮度(尼特)", settings_box))
        self.sdr_spin = QSpinBox(settings_box)
        self.sdr_spin.setRange(ff.SDR_NITS_MIN, ff.SDR_NITS_MAX)
        self.sdr_spin.setSingleStep(5)
        self.sdr_spin.setValue(int(ff.normalize_sdr_nits(self.settings.modeb_sdr_nits)))
        self.sdr_spin.setFixedWidth(64)
        self.sdr_spin.setToolTip(
            "SDR 目标显示亮度（尼特），对应 PotPlayer「SDR 显示器亮度」/ MPC「SDR 亮度」\n"
            "默认 100；数值越大成片越暗、越小越亮（50–300）\n"
            "HDR10 按左侧所选方式（元数据 Spline / 固定值 Hable）映射；HLG 走 ffmpeg；关闭映射时不可调，Dolby Vision 暂不受影响")
        row1.addWidget(self.sdr_spin)
        row1.addStretch(1)
        form.addLayout(row1, 1, 1)

        # 行 2：统一输出尺寸（与模式A同一套选项：复选框 + 目标尺寸 + 补边方式）
        form.addWidget(QLabel("输出画布", settings_box), 2, 0)
        row_canvas = QHBoxLayout()
        row_canvas.setSpacing(8)
        self.canvas_check = QCheckBox("统一输出尺寸", settings_box)
        self.canvas_check.setChecked(bool(self.settings.modeb_canvas))
        self.canvas_check.setToolTip("把各视频导出成同一尺寸；不勾选则按各自原分辨率导出")
        row_canvas.addWidget(self.canvas_check)

        self.canvas_combo = QComboBox(settings_box)
        for label, size in CANVAS_CHOICES:
            self.canvas_combo.addItem(label, size)
        # findData 对 tuple 类型的 itemData 匹配不可靠（PySide6 实测返回 -1），
        # 这里按值逐个比对，保证上次选的尺寸重启后能还原。
        wanted = tuple(self.settings.modeb_canvas_size or (3840, 2160))
        idx = next((i for i in range(self.canvas_combo.count())
                    if tuple(self.canvas_combo.itemData(i)) == wanted), 0)
        self.canvas_combo.setCurrentIndex(idx)
        self.canvas_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.canvas_combo.setMinimumWidth(self.canvas_combo.sizeHint().width())
        self.canvas_combo.setToolTip("统一后的目标尺寸")
        row_canvas.addWidget(self.canvas_combo)

        row_canvas.addSpacing(12)
        self.fit_combo = QComboBox(settings_box)
        for label, keep in FIT_CHOICES:
            self.fit_combo.addItem(label, keep)
        self.fit_combo.setCurrentIndex(0 if not self.settings.modeb_keep_bars else 1)
        self.fit_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.fit_combo.setMinimumWidth(self.fit_combo.sizeHint().width())
        self.fit_combo.setToolTip(
            "裁黑边：放大铺满画布，多余部分裁掉\n"
            "补黑边：整幅保留，四周补黑边（模拟截屏）")
        row_canvas.addWidget(self.fit_combo)
        row_canvas.addStretch(1)
        form.addLayout(row_canvas, 2, 1)

        # 行 3：输出路径
        form.addWidget(QLabel("输出路径", settings_box), 3, 0)
        row_path = QHBoxLayout()
        row_path.setSpacing(8)
        self.output_edit = QLineEdit(self.settings.output_dir, settings_box)
        self.output_edit.setPlaceholderText("留空则输出到视频所在目录的「截图」文件夹")
        self.output_edit.textChanged.connect(self._schedule_preview)
        row_path.addWidget(self.output_edit, 1)
        self.browse_btn = QPushButton("浏览…", settings_box)
        self.browse_btn.setFixedWidth(112)
        self.browse_btn.clicked.connect(self._choose_output)
        row_path.addWidget(self.browse_btn)
        self.open_output_btn = QPushButton("打开", settings_box)
        self.open_output_btn.setFixedWidth(72)
        self.open_output_btn.setToolTip("打开输出目录")
        self.open_output_btn.clicked.connect(self._open_output_dir)
        row_path.addWidget(self.open_output_btn)
        form.addLayout(row_path, 3, 1)

        # 行 4：命名预览 + 完成后打开 + 开始 / 取消
        form.addWidget(QLabel("命名预览", settings_box), 4, 0)
        self.preview_label = QLabel("—", settings_box)
        self.preview_label.setObjectName("preview")
        self.preview_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.preview_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.preview_label.setMinimumHeight(28)

        self.start_btn = QPushButton("开始截图", settings_box)
        self.start_btn.setObjectName("primary")
        self.start_btn.setFixedWidth(112)
        self.start_btn.setDefault(True)
        self.start_btn.clicked.connect(self._start)

        self.cancel_btn = QPushButton("取消", settings_box)
        self.cancel_btn.setFixedWidth(72)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)

        self.open_when_done_check = QCheckBox("完成后打开输出目录", settings_box)
        self.open_when_done_check.setChecked(self.settings.open_when_done)

        row_preview = QHBoxLayout()
        row_preview.setSpacing(8)
        row_preview.addWidget(self.preview_label, 1)
        row_preview.addWidget(self.open_when_done_check)
        row_preview.addWidget(self.start_btn)
        row_preview.addWidget(self.cancel_btn)
        form.addLayout(row_preview, 4, 1)
        splitter.addWidget(settings_box)

        # 截图设置改动即存，避免程序被强制结束时丢失
        self.frame_edit.textChanged.connect(self._schedule_settings)
        self.fps_spin.valueChanged.connect(self._schedule_settings)
        self.custom_edit.textChanged.connect(self._schedule_settings)
        self.output_edit.textChanged.connect(self._schedule_settings)
        self.open_when_done_check.toggled.connect(self._schedule_settings)
        self.concurrency_spin.valueChanged.connect(self._schedule_settings)
        self.tonemap_combo.currentIndexChanged.connect(self._schedule_settings)
        self.tonemap_combo.currentIndexChanged.connect(self._on_tonemap_changed)
        self.sdr_spin.valueChanged.connect(self._schedule_settings)
        self.hdr_method_combo.currentIndexChanged.connect(self._schedule_settings)
        self._on_tonemap_changed()
        self.canvas_check.toggled.connect(self._on_canvas_changed)
        self.canvas_combo.currentIndexChanged.connect(self._schedule_settings)
        self.fit_combo.currentIndexChanged.connect(self._schedule_settings)
        self._on_canvas_changed()

        # ---- 日志与操作
        log_box = QWidget(splitter)
        bottom = QVBoxLayout(log_box)
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setSpacing(6)

        self.log_view = QPlainTextEdit(log_box)
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        bottom.addWidget(self.log_view, 1)

        splitter.addWidget(log_box)

        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 0)
        splitter.setStretchFactor(2, 1)
        # 设置区高度贴合内容，避免下方留出空白
        settings_height = settings_box.sizeHint().height()
        splitter.setSizes([430, settings_height, 120])

        # ---- 底部：进度 + 状态
        status_row = QHBoxLayout()
        status_row.setSpacing(10)
        self.progress = QProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.setVisible(False)
        status_row.addWidget(self.progress, 1)
        self.status_label = QLabel("就绪", self)
        self.status_label.setObjectName("status")
        status_row.addWidget(self.status_label)
        outer.addLayout(status_row)

    def _build_menu(self) -> None:
        # 不建菜单栏，只保留快捷键。
        # 快捷键作用域限定在本页内：两个选项卡都有 F5，用 WindowShortcut 会冲突。
        def add(action: QAction) -> None:
            action.setShortcutContext(Qt.WidgetWithChildrenShortcut)
            self.addAction(action)

        start_action = QAction("开始截图", self)
        start_action.setShortcut("F5")
        start_action.triggered.connect(self._start)
        add(start_action)

        add_action = QAction("添加文件", self)
        add_action.setShortcut(QKeySequence.Open)
        add_action.triggered.connect(self._choose_files)
        add(add_action)

        folder_action = QAction("添加文件夹", self)
        folder_action.setShortcut("Ctrl+Shift+O")
        folder_action.triggered.connect(self._choose_folder)
        add(folder_action)

    def _restore_state(self) -> None:
        self._name_width_locked = bool(self.settings.name_width_locked)
        if self._name_width_locked and self.settings.name_width > 0:
            self._setting_name_width = True
            try:
                self.table.setColumnWidth(COL_NAME, self.settings.name_width)
            finally:
                self._setting_name_width = False

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        # 窗口变宽变窄时重新分配文件名列的剩余宽度
        self._autofit_name_column()

    def eventFilter(self, obj, event):  # noqa: N802
        # 表格自身的尺寸变化（布局变化、显示/隐藏滚动条）也要重算
        if obj is self.table and event.type() == QEvent.Resize:
            self._autofit_name_column()
        return super().eventFilter(obj, event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        # 首次显示时 viewport 还没完成布局，延后一拍再算
        if not self._autofit_done:
            self._autofit_done = True
            QTimer.singleShot(0, self._autofit_name_column)

    # ------------------------------------------------------------ 拖放支持
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls() or event.mimeData().hasText():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls() or event.mimeData().hasText():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        mime = event.mimeData()
        raw: list[str] = []
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    raw.append(url.toLocalFile())
        if not raw and mime.hasText():
            raw = split_path_text(mime.text())
        if raw:
            self._add_paths(raw)
            event.acceptProposedAction()
        else:
            event.ignore()

    # ------------------------------------------------------------ 列表操作
    def _on_path_input_enter(self) -> None:
        text = self.path_input.text()
        paths = split_path_text(text)
        if not paths:
            return
        self._add_paths(paths)
        self.path_input.clear()

    def _choose_files(self) -> None:
        start_dir = self.settings.last_input_dir or str(Path.home())
        pattern = "视频文件 (" + " ".join(f"*{ext}" for ext in sorted(VIDEO_EXTENSIONS)) + ");;所有文件 (*.*)"
        files, _ = QFileDialog.getOpenFileNames(self, "选择视频文件", start_dir, pattern)
        if files:
            self.settings.last_input_dir = str(Path(files[0]).parent)
            self._add_paths(files)

    def _choose_folder(self) -> None:
        start_dir = self.settings.last_input_dir or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "选择包含视频的文件夹", start_dir)
        if folder:
            self.settings.last_input_dir = folder
            self._add_paths([folder])

    def _add_paths(self, raw_paths: list[str]) -> None:
        videos, ignored = collect_videos(raw_paths, recursive=True)
        if not videos and not ignored:
            return

        existing = {os.path.normcase(os.path.abspath(p)) for p in self._paths}
        added = 0
        for path in videos:
            key = os.path.normcase(os.path.abspath(path))
            if key in existing:
                continue
            existing.add(key)
            self._paths.append(path)
            added += 1

        if ignored:
            preview = "、".join(Path(p).name for p in ignored[:5])
            more = f" 等 {len(ignored)} 个" if len(ignored) > 5 else ""
            self._append_log(f"已排除非视频/无效路径：{preview}{more}")

        if added:
            self._append_log(f"已添加 {added} 个视频文件")
        elif ignored:
            self._append_log("没有新的视频文件被添加")
        self._refresh_table()
        self._refresh_preview()
        self._start_probe(videos=[p for p in self._paths if p not in self._info])

    def _remove_selected(self) -> None:
        rows = sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True)
        if not rows:
            return
        for row in rows:
            if 0 <= row < len(self._paths):
                path = self._paths.pop(row)
                self._info.pop(path, None)
        self._refresh_table()
        self._refresh_preview()

    def _clear_list(self) -> None:
        if not self._paths:
            return
        self._paths.clear()
        self._info.clear()
        self._refresh_table()
        self._refresh_preview()

    # ------------------------------------------------------------ 命名标识
    def _label_key(self, path: str) -> str:
        return os.path.normcase(os.path.abspath(path))

    def row_label(self, path: str) -> str:
        return self._labels.get(self._label_key(path), "")

    def _label_item(self, path: str) -> QTableWidgetItem:
        label = self.row_label(path)
        item = QTableWidgetItem(label)
        item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        if label:
            item.setForeground(QColor("#1f2430"))
        else:
            item.setForeground(QColor("#7c8593"))
            item.setToolTip("留空则用「批量命名标识」，批量也留空则用视频文件名")
        return item

    def _lock_cells_except_label(self) -> None:
        """只有「命名标识」列可编辑，其余列设为只读。"""
        for row in range(self.table.rowCount()):
            for col in range(len(COLUMNS)):
                if col == COL_LABEL:
                    continue
                item = self.table.item(row, col)
                if item is not None:
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != COL_LABEL:
            return
        row = item.row()
        if row < 0 or row >= len(self._paths):
            return
        path = self._paths[row]
        key = self._label_key(path)
        text = sanitize_field(item.text())
        if text:
            self._labels[key] = text
        else:
            self._labels.pop(key, None)
        if item.text() != text:
            self.table.blockSignals(True)
            try:
                item.setText(text)
            finally:
                self.table.blockSignals(False)
        item.setForeground(QColor("#1f2430") if text else QColor("#7c8593"))
        self._schedule_settings()

    # ------------------------------------------------------------ 表格刷新
    def _refresh_table(self) -> None:
        width = serial_width(len(self._paths))
        self.table.setUpdatesEnabled(False)
        # 填充期间屏蔽 itemChanged，否则每行都会触发一次「标识被改动」
        self.table.blockSignals(True)
        try:
            self._fill_rows(width)
        finally:
            self.table.blockSignals(False)
        self.table.setUpdatesEnabled(True)

        count = len(self._paths)
        self.count_label.setText(f"共 {count} 个文件")
        self.start_btn.setEnabled(count > 0 and self._worker is None)
        self._update_title()

    def _fill_rows(self, width: int) -> None:
        self.table.setRowCount(len(self._paths))
        for row, path in enumerate(self._paths):
            serial = str(row + 1).zfill(width)
            info = self._info.get(path)

            item_serial = QTableWidgetItem(serial)
            item_serial.setTextAlignment(Qt.AlignCenter)
            item_serial.setForeground(QColor("#8a929e"))
            self.table.setItem(row, COL_SERIAL, item_serial)

            item_name = QTableWidgetItem(Path(path).name)
            item_name.setToolTip(path)
            item_name.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.table.setItem(row, COL_NAME, item_name)

            def cell(text: str, tooltip: str = "") -> QTableWidgetItem:
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignCenter)
                if tooltip:
                    it.setToolTip(tooltip)
                return it

            if info:
                color = cell(info.color_text)
                if info.is_hdr:
                    color.setForeground(QColor("#b8860b"))
                    lines = []
                    if info.dynamic_hdr:
                        lines.append(f"动态元数据：{info.dynamic_hdr}")
                    lines += [
                        f"传输函数：{info.color_transfer or '未知'}",
                        f"色域：{info.color_primaries or '未知'}",
                        f"像素格式：{info.pix_fmt or '未知'}",
                    ]
                    color.setToolTip("\n".join(lines))
                self.table.setItem(row, COL_COLOR, color)
                self.table.setItem(row, COL_RES, cell(info.resolution))
                self.table.setItem(row, COL_FPS, cell(format_fps(info.fps)))
                self.table.setItem(row, COL_DUR, cell(info.duration_text))
                self.table.setItem(
                    row, COL_FRAMES,
                    cell(str(info.frame_count) if info.frame_count else "未知"),
                )
                self.table.setItem(row, COL_CODEC, cell(info.codec_text))
                self.table.setItem(row, COL_DEPTH, cell(info.bit_depth_text))
            else:
                for col in (COL_COLOR, COL_RES, COL_FPS, COL_DUR, COL_FRAMES, COL_CODEC, COL_DEPTH):
                    self.table.setItem(row, col, cell("…"))
            item_path = QTableWidgetItem(path)
            item_path.setForeground(QColor("#7c8593"))
            self.table.setItem(row, COL_PATH, item_path)
            self.table.setItem(row, COL_LABEL, self._label_item(path))
        self._lock_cells_except_label()

    # ------------------------------------------------------------ 列显隐 / 排序
    def _show_header_menu(self, pos) -> None:
        menu = QMenu(self.table)
        for col, title in enumerate(COLUMNS):
            action = QAction(title, menu)
            action.setCheckable(True)
            action.setChecked(not self.table.isColumnHidden(col))
            # 序号和文件名不允许隐藏
            action.setEnabled(col not in (COL_SERIAL, COL_NAME))
            action.toggled.connect(lambda checked, c=col: self._set_column_visible(c, checked))
            menu.addAction(action)
        menu.addSeparator()
        reset = menu.addAction("恢复默认列")
        reset.triggered.connect(self._reset_columns)
        menu.exec(self.table.horizontalHeader().mapToGlobal(pos))

    def _set_column_visible(self, col: int, visible: bool) -> None:
        self.table.setColumnHidden(col, not visible)
        if visible and not self.table.columnWidth(col):
            self._setting_name_width = True
            try:
                self.table.setColumnWidth(col, COLUMN_WIDTHS.get(col, 100))
            finally:
                self._setting_name_width = False
        self._autofit_name_column()
        self.settings.visible_columns = self._visible_columns()
        self._schedule_settings()

    def _reset_columns(self) -> None:
        self._name_width_locked = False
        self.settings.name_width_locked = False
        self.settings.name_width = 0
        self._setting_name_width = True
        try:
            for col in range(len(COLUMNS)):
                visible = col in DEFAULT_VISIBLE
                self.table.setColumnHidden(col, not visible)
                self.table.setColumnWidth(col, COLUMN_WIDTHS.get(col, 100))
        finally:
            self._setting_name_width = False
        self._reset_column_order()
        self._autofit_name_column()
        self.settings.visible_columns = self._visible_columns()
        self._schedule_settings()

    def _visible_columns(self) -> list[int]:
        return [c for c in range(len(COLUMNS)) if not self.table.isColumnHidden(c)]

    def _free_width(self) -> int:
        """表格可用宽度减去所有可见固定列宽，剩下给文件名列。"""
        used = sum(
            self.table.columnWidth(c)
            for c in range(len(COLUMNS))
            if c != COL_NAME and not self.table.isColumnHidden(c)
        )
        # viewport 宽度已经扣掉了竖向滚动条和边框
        return self.table.viewport().width() - used

    def _autofit_name_column(self) -> None:
        """把剩余宽度补给「文件名」列；用户手动拖过后就不再自动改。"""
        if self._name_width_locked:
            return
        width = self._free_width()
        if width <= 0:
            return
        target = max(COLUMN_WIDTHS.get(COL_NAME, 220), width)
        if abs(self.table.columnWidth(COL_NAME) - target) > 1:
            self._setting_name_width = True
            try:
                self.table.setColumnWidth(COL_NAME, target)
            finally:
                self._setting_name_width = False

    def _on_section_resized(self, col: int, _old: int, _new: int) -> None:
        """记录用户手动调整过的列宽；文件名列被拖过就不再自动伸缩。"""
        if self._setting_name_width or col != COL_NAME or not self._autofit_done:
            return
        self._name_width_locked = True
        self.settings.name_width_locked = True
        self.settings.name_width = self.table.columnWidth(COL_NAME)
        self._schedule_settings()

    def _apply_visible_columns(self) -> None:
        visible = set(self.settings.visible_columns or DEFAULT_VISIBLE)
        visible.update({COL_SERIAL, COL_NAME, COL_LABEL})
        for col in range(len(COLUMNS)):
            self.table.setColumnHidden(col, col not in visible)
        self._autofit_name_column()

    # ------------------------------------------------------------ 列顺序
    def _current_column_order(self) -> list[int]:
        """按界面上的实际显示顺序返回逻辑列号。"""
        header = self.table.horizontalHeader()
        order: list[int] = []
        for visual in range(len(COLUMNS)):
            logical = header.logicalIndex(visual)
            if logical >= 0 and logical not in order:
                order.append(logical)
        for col in range(len(COLUMNS)):
            if col not in order:
                order.append(col)
        return order

    def _apply_column_order(self) -> None:
        order = self.settings.column_order
        if not order:
            return
        valid = [c for c in order if 0 <= c < len(COLUMNS)]
        for col in range(len(COLUMNS)):
            if col not in valid:
                valid.append(col)
        self._move_sections(valid)

    def _reset_column_order(self) -> None:
        self._move_sections(list(range(len(COLUMNS))))
        self.settings.column_order = list(range(len(COLUMNS)))
        self._schedule_settings()

    def _move_sections(self, order: list[int]) -> None:
        """把各逻辑列按 order 依次摆到对应的显示位置。"""
        header = self.table.horizontalHeader()
        header.blockSignals(True)
        try:
            for target, logical in enumerate(order):
                current = header.visualIndex(logical)
                if current != target and current >= 0:
                    header.moveSection(current, target)
        finally:
            header.blockSignals(False)

    def _on_section_moved(self, *_args) -> None:
        self.settings.column_order = self._current_column_order()
        self._schedule_settings()

    def _on_selection_changed(self) -> None:
        self.remove_btn.setEnabled(bool(self.table.selectedIndexes()))

    def _update_title(self) -> None:
        # 页面自己不再管窗口标题，交给外壳统一显示
        pass

    # ------------------------------------------------------------ 预览
    def _schedule_settings(self, *_args) -> None:
        """设置改动后延迟落盘，避免连续输入时频繁写注册表。"""
        self._settings_timer.start()

    def _collect_settings(self) -> Settings:
        data = self.settings
        data.frame_spec = self.frame_edit.text()
        data.fps = float(self.fps_spin.value())
        data.custom_field = self.custom_edit.text()
        data.output_dir = self.output_edit.text()
        data.open_when_done = self.open_when_done_check.isChecked()
        data.concurrency = int(self.concurrency_spin.value())
        data.tonemap = self.tonemap_combo.currentData() or ff.TONEMAP_AUTO
        data.modeb_sdr_nits = int(self.sdr_spin.value())
        data.modeb_hdr_method = ff.normalize_hdr_method(self.hdr_method_combo.currentData())
        data.modeb_canvas = self.canvas_check.isChecked()
        size = self.canvas_combo.currentData()
        if size:
            data.modeb_canvas_size = [int(size[0]), int(size[1])]
        data.modeb_keep_bars = bool(self.fit_combo.currentData())
        data.modeb_labels = {p: label for p, label in self._labels.items() if label}
        return data

    def _persist_settings(self) -> None:
        self._settings_timer.stop()
        save_settings(self._collect_settings())

    def _schedule_preview(self) -> None:
        self._preview_timer.start()

    # ------------------------------------------------------------ 统一输出尺寸
    def _canvas_size(self) -> tuple[int, int] | None:
        """当前要用的统一分辨率。未勾选「统一输出尺寸」时返回 None。"""
        if not self.canvas_check.isChecked():
            return None
        size = self.canvas_combo.currentData()
        if not size:
            return None
        return int(size[0]), int(size[1])

    def _on_canvas_changed(self, *_args) -> None:
        """勾选状态变了，同步子控件的可用性。"""
        on = self.canvas_check.isChecked()
        self.canvas_combo.setEnabled(on)
        self.fit_combo.setEnabled(on)
        self._schedule_settings()

    def _on_tonemap_changed(self, *_args) -> None:
        """关闭色调映射时 SDR 亮度没有意义；运行中两个控件都不可动。"""
        on = (self.tonemap_combo.currentData() or ff.TONEMAP_AUTO) != ff.TONEMAP_OFF
        editable = on and self.tonemap_combo.isEnabled()
        self.sdr_spin.setEnabled(editable)
        self.hdr_method_combo.setEnabled(editable)

    def _on_frame_text_changed(self) -> None:
        """帧号框里写了「10000,25」时，把 25 同步到截图帧率。"""
        if self._syncing_fps:
            return
        try:
            parsed = parse_frame_input(self.frame_edit.text())
        except FrameSpecError:
            pass
        else:
            if parsed.fps is not None and abs(self.fps_spin.value() - parsed.fps) > 1e-9:
                self._syncing_fps = True
                try:
                    self.fps_spin.setValue(parsed.fps)
                finally:
                    self._syncing_fps = False
        self._schedule_preview()

    def _read_frame_input(self):
        """解析帧号框；帧率框的值优先于输入里附带的帧率。"""
        parsed = parse_frame_input(self.frame_edit.text())
        return parsed.frame, float(self.fps_spin.value())

    def _refresh_preview(self) -> None:
        try:
            frame, fps = self._read_frame_input()
        except FrameSpecError as exc:
            self.preview_label.setText(f"<span style='color:#c0392b'>帧号有误：{exc}</span>")
            return

        custom = sanitize_field(self.custom_edit.text())
        fps_text = format_fps(fps)
        width = serial_width(len(self._paths))
        # 只预览首个文件的成品名：列表里每个文件可以有自己的命名标识
        label = resolve_label(self.row_label(self._paths[0]), custom,
                              self._paths[0]) if self._paths else custom
        text = build_filename("1".zfill(width), frame, fps_text, label)
        self.preview_label.setText(text)

    # ------------------------------------------------------------ 探测
    def _start_probe(self, videos: list[str] | None = None) -> None:
        if self._closing:
            return
        targets = videos if videos is not None else [p for p in self._paths if p not in self._info]
        targets = [p for p in targets if p not in self._info]
        if not targets or not ff.ffprobe_path():
            return
        if self._probe_running():
            # 已有探测在跑，等它结束后再补一次
            QTimer.singleShot(400, lambda: self._start_probe(videos))
            return
        worker = ProbeWorker(targets, self)
        worker.probed.connect(self._on_probed)
        worker.failed.connect(self._on_probe_failed)
        worker.finished.connect(self._on_probe_finished)
        self._probe_worker = worker
        worker.start()

    def _probe_running(self) -> bool:
        worker = self._probe_worker
        if worker is None:
            return False
        try:
            return worker.isRunning()
        except RuntimeError:  # C++ 对象已被销毁
            self._probe_worker = None
            return False

    def _on_probe_finished(self) -> None:
        worker = self._probe_worker
        self._probe_worker = None
        if worker is not None:
            try:
                worker.deleteLater()
            except RuntimeError:
                pass

    def _on_probed(self, path: str, info: ff.VideoInfo) -> None:
        self._info[path] = info
        self._refresh_table()

    def _on_probe_failed(self, path: str, message: str) -> None:
        self._append_log(f"无法读取视频信息：{Path(path).name}（{message}）")
        self._refresh_table()

    # ------------------------------------------------------------ 运行
    def _output_dir_for(self, first_video: str) -> str:
        text = self.output_edit.text().strip().strip('"')
        if text:
            return str(Path(text).expanduser())
        return str(Path(first_video).parent / "截图")

    def _validate(self) -> tuple[int, float, str] | None:
        try:
            frame, fps = self._read_frame_input()
        except FrameSpecError as exc:
            QMessageBox.warning(self, "帧号有误", str(exc))
            self.frame_edit.setFocus()
            return None

        if not self._paths:
            QMessageBox.information(self, "没有视频", "请先添加视频文件")
            return None

        if not ff.ffmpeg_path() or not ff.ffprobe_path():
            QMessageBox.critical(
                self, "缺少 ffmpeg",
                "未找到 ffmpeg/ffprobe。\n\n请安装 ffmpeg 并加入 PATH，"
                "或把 ffmpeg.exe、ffprobe.exe 放到程序所在目录。",
            )
            return None

        return frame, fps, sanitize_field(self.custom_edit.text())

    def _start(self) -> None:
        if self._worker is not None:
            return
        checked = self._validate()
        if not checked:
            return
        frame, fps, custom = checked

        output_dir = self._output_dir_for(self._paths[0])
        if not self.output_edit.text().strip():
            self._append_log(f"未指定输出路径，使用默认位置：{output_dir}")

        width = serial_width(len(self._paths))
        items = [
            JobItem(path=path, serial=str(i + 1).zfill(width), width=width,
                    label=self.row_label(path))
            for i, path in enumerate(self._paths)
        ]

        self.log_view.clear()
        self._set_subtitle("")
        concurrency = self.concurrency_spin.value()
        canvas = self._canvas_size()
        keep_bars = bool(self.fit_combo.currentData())
        canvas_note = ""
        if canvas:
            canvas_note = " · 统一画布 %d×%d（%s）" % (
                canvas[0], canvas[1], "补黑边" if keep_bars else "裁黑边")
        self._append_log(
            f"开始截图：{len(items)} 个视频 × 第 {frame} 帧 → {output_dir}{canvas_note}"
        )

        worker = ScreenshotWorker(
            items=items,
            frame=frame,
            fps=fps,
            custom_field=custom,
            output_dir=output_dir,
            concurrency=concurrency,
            tonemap=self.tonemap_combo.currentData() or ff.TONEMAP_AUTO,
            sdr_nits=int(self.sdr_spin.value()),
            hdr_method=self.hdr_method_combo.currentData() or ff.HDR_METHOD_METADATA,
            canvas=canvas,
            keep_bars=keep_bars,
            parent=self,
        )
        worker.progressed.connect(self._on_progress)
        worker.probed.connect(self._on_probed)
        worker.log.connect(self._append_log)
        worker.finished_with.connect(self._on_finished)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker

        total = max(1, len(items))
        self.progress.setRange(0, total)
        self.progress.setValue(0)
        self._set_running(True)
        worker.start()

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("正在取消…")
            self._append_log("已请求取消，等待正在处理的视频结束…")

    def _set_running(self, running: bool) -> None:
        self.start_btn.setEnabled(not running and bool(self._paths))
        self.cancel_btn.setEnabled(running)
        for widget in (
            self.add_files_btn, self.add_folder_btn, self.remove_btn,
            self.clear_btn, self.add_input_btn, self.path_input,
            self.browse_btn, self.open_output_btn, self.frame_edit,
            self.fps_spin, self.custom_edit, self.output_edit,
            self.concurrency_spin, self.open_when_done_check,
            self.tonemap_combo, self.hdr_method_combo, self.sdr_spin,
            self.canvas_check, self.canvas_combo, self.fit_combo,
        ):
            widget.setEnabled(not running)
        # 跑完恢复控件时，画布与亮度的子控件要跟着各自开关的状态走
        if not running:
            self._on_canvas_changed()
        self._on_tonemap_changed()
        # 运行中不允许改命名标识，否则改到一半结果就对不上文件名
        self.table.setEditTriggers(
            QAbstractItemView.NoEditTriggers if running
            else QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        if running:
            self.status_label.setText("正在截图…")
        self.progress.setVisible(running)

    def _on_progress(self, done: int, total: int, action: str) -> None:
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(done)
        self.status_label.setText(f"{action}")

    def _set_subtitle(self, text: str) -> None:
        if self._subtitle == text:
            return
        self._subtitle = text
        self._update_title()

    def _on_finished(self, result: BatchResult) -> None:
        self._worker = None
        self._set_running(False)
        self._set_subtitle("")
        self.progress.setValue(self.progress.maximum())

        if result.cancelled:
            self.status_label.setText(
                f"已取消：完成 {result.ok}，未处理 {result.cancelled_count}，失败 {result.failed}"
            )
        else:
            self.status_label.setText(
                f"完成：成功 {result.ok}，失败 {result.failed}，跳过 {result.skipped}"
            )

        self._append_log(
            f"任务结束：成功 {result.ok}，失败 {result.failed}，"
            f"已存在跳过 {result.skipped}，输出目录 {result.output_dir}"
        )

        if result.errors:
            self._append_log("错误明细：")
            for message in result.errors[:50]:
                self._append_log(f"  · {message}")
            if len(result.errors) > 50:
                self._append_log(f"  … 其余 {len(result.errors) - 50} 条略")

        if result.ok and not result.cancelled and self.open_when_done_check.isChecked():
            open_directory(result.output_dir)

        if result.failed and not result.cancelled:
            QMessageBox.warning(
                self, "部分视频未能截图",
                f"成功 {result.ok} 个，失败 {result.failed} 个。\n详见下方日志。",
            )

    # ------------------------------------------------------------ 杂项
    def _build_table_menu(self) -> QMenu:
        """表格右键菜单（全部中文）。"""
        menu = QMenu(self.table)
        menu.addAction("移除选中", self._remove_selected)
        menu.addSeparator()
        menu.addAction("清空列表", self._clear_list)
        menu.addSeparator()
        menu.addAction("打开所在文件夹", self._open_selected_folder)
        menu.addAction("复制文件名", self._copy_selected_names)
        menu.addAction("复制完整路径", self._copy_selected_paths)
        return menu

    def _show_table_menu(self, pos) -> None:
        index = self.table.indexAt(pos)
        if not index.isValid():
            return
        if not self.table.selectionModel().isRowSelected(index.row(), index.parent()):
            self.table.selectRow(index.row())
        self._build_table_menu().exec(self.table.viewport().mapToGlobal(pos))

    def _selected_paths(self) -> list[str]:
        rows = sorted({index.row() for index in self.table.selectedIndexes()})
        return [self._paths[r] for r in rows if 0 <= r < len(self._paths)]

    def _open_selected_folder(self) -> None:
        paths = self._selected_paths()
        if not paths:
            return
        open_directory(str(Path(paths[0]).parent))

    def _copy_selected_names(self) -> None:
        paths = self._selected_paths()
        if paths:
            QApplication.clipboard().setText("\n".join(Path(p).name for p in paths))

    def _copy_selected_paths(self) -> None:
        paths = self._selected_paths()
        if paths:
            QApplication.clipboard().setText("\n".join(paths))

    def _append_log(self, message: str) -> None:
        self.log_view.appendPlainText(message)

    def _choose_output(self) -> None:
        start_dir = self.output_edit.text().strip() or self.settings.last_input_dir
        folder = QFileDialog.getExistingDirectory(
            self, "选择输出目录", start_dir or str(Path.home())
        )
        if folder:
            # 显示成 Windows 习惯的反斜杠，和资源管理器里看到的一致
            self.output_edit.setText(os.path.normpath(folder))

    def _open_output_dir(self) -> None:
        text = self.output_edit.text().strip()
        if not text:
            if self._paths:
                text = self._output_dir_for(self._paths[0])
            else:
                QMessageBox.information(self, "输出路径为空", "请先指定输出路径")
                return
        path = Path(text)
        if not path.exists():
            QMessageBox.information(self, "目录不存在", f"目录不存在：\n{path}")
            return
        open_directory(str(path))

    def _check_tools(self) -> None:
        if not ff.ffmpeg_path() or not ff.ffprobe_path():
            self._append_log(
                "提示：未找到 ffmpeg/ffprobe。请安装 ffmpeg 并加入 PATH，"
                "或把 ffmpeg.exe、ffprobe.exe 放到程序所在目录。"
            )

    def _show_about(self) -> None:
        QMessageBox.about(
            self, f"关于 {APP_NAME}",
            f"<p style='font-size:16px'><b>{APP_NAME}</b>"
            f"<span style='color:#8a929e'>　v{APP_VERSION}</span></p>"
            f"<p style='color:#6b7480'>{APP_TAGLINE}</p>"
            "<p>命名规则<br><code>序号_帧号,截图帧率_命名标识.png</code><br>"
            "例如 <code>01_12333,25_版本1.png</code><br>"
            "<span style='color:#8a929e'>命名标识优先取文件自己的，其次取「批量命名标识」，"
            "都空则用视频文件名</span></p>"
            "<p style='color:#8a929e'>基于 ffmpeg / ffprobe</p>",
        )

    # ------------------------------------------------------------ 生命周期
    def closeEvent(self, event) -> None:  # noqa: N802
        if self.shutdown():
            event.accept()
        else:
            event.ignore()

    def shutdown(self, wait: bool = True) -> bool:
        """外壳关闭窗口时调用：停掉后台任务并保存设置。

        返回 True 表示可以退出；False 表示用户在确认框里选择了「不退出」。
        """
        if self._worker is not None:
            if not wait:
                self._worker.cancel()
            else:
                answer = QMessageBox.question(
                    self, "任务进行中", "截图任务尚未完成，确定退出吗？",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    return False
                self._worker.cancel()
                self._worker.wait(5000)

        if self._probe_running():
            self._probe_worker.cancel()
            self._probe_worker.wait(3000)

        self._closing = True

        self._collect_settings()
        save_settings(self.settings)
        return True
