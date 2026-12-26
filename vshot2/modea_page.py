"""模式A选项卡：多版本同集视频，自动截到「同一帧」。

界面结构：
上=版本列表，中=取帧设置，下=切点表 + 日志。

算法换成了 v2 的 A + C 组合流水线（见 pipeline.py）：
音频对齐标定偏移 → 基准版找切点 → 各版本窗口搜索 → 出图。
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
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
from . import pipeline
from .appconfig import Settings, save_settings
from .batch import ProbeWorker, open_directory
from .config import (
    CANVAS_CHOICES,
    FIT_CHOICES,
    VIDEO_EXTENSIONS,
    collect_videos,
    split_path_text,
)
from .matchcore import SAME_FRAME
from .naming import sanitize_field
from .worker import ModeAWorker, _frame_label, _hms, error_texts, info_texts
from .pipeline import frame_of

TONEMAP_CHOICES = (("自动", True), ("关闭", False))

GROUP_COLUMNS = ["序号", "时间", "找到的版本", "各版本帧号", "结果"]
(GCOL_SERIAL, GCOL_TIME, GCOL_HITS, GCOL_PTS, GCOL_STATE) = range(5)

GROUP_TIPS = {
    GCOL_SERIAL: "截取点序号",
    GCOL_TIME: "该帧在基准版中的时间",
    GCOL_HITS: "找到同一帧的版本数",
    GCOL_PTS: "各版本帧号，V1 为第 1 个版本\n"
              "「20353,25」= 第 20353 帧、25 fps\n"
              "相似度 ≥0.97 为同一帧，0.90~0.97 基本一致",
    GCOL_STATE: "全部找到 / 部分找到 / 缺版本",
}

JOB_COLUMNS = ["序号", "文件名", "探测", "帧率", "时长", "起点", "画幅", "路径", "命名标识"]
(JCOL_SERIAL, JCOL_NAME, JCOL_STATE, JCOL_FPS,
 JCOL_DURATION, JCOL_START, JCOL_GEOMETRY, JCOL_PATH, JCOL_LABEL) = range(9)

JOB_TIPS = {
    JCOL_SERIAL: "版本序号",
    JCOL_NAME: "基准版由程序自动挑选",
    JCOL_STATE: "可用 / 不可用（悬停看原因）",
    JCOL_FPS: "帧率",
    JCOL_DURATION: "时长",
    JCOL_START: "首帧时间戳，非 0 时自动补偿",
    JCOL_GEOMETRY: "分辨率",
    JCOL_LABEL: "导出文件名中的命名标识，双击可改\n"
                "留空则用视频文件名",
}


class ModeAPage(QWidget):
    def __init__(self, settings: Settings, parent=None) -> None:
        super().__init__(parent)
        self.settings: Settings = settings
        self._paths: list[str] = []
        # 命名标识：{规范化路径: 标识}。只有用户填过的才在里面，
        # 没填的行导出时退回视频文件名。
        self._labels: dict[str, str] = {
            os.path.normcase(os.path.abspath(p)): label
            for p, label in (self.settings.modea_labels or {}).items()
        }
        self._worker: ModeAWorker | None = None
        # 拖进来就立刻探测到的流信息（只读文件头，几十毫秒），
        # 让「探测/帧率/时长/起点/画幅」不用等整轮分析就能显示
        self._info: dict[str, ff.VideoInfo] = {}
        self._probe_errors: dict[str, str] = {}
        self._probe_worker: ProbeWorker | None = None
        self._points: list = []
        self._summaries: list = []
        self._closing = False
        self._autofit_done = False
        self._open_when_done = False

        self._settings_timer = QTimer(self)
        self._settings_timer.setSingleShot(True)
        self._settings_timer.setInterval(600)
        self._settings_timer.timeout.connect(self._persist_settings)

        self.setAcceptDrops(True)
        self._build_ui()
        self._build_actions()
        self._refresh_table()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        splitter = QSplitter(Qt.Vertical, self)
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)

        # ---- 版本列表
        list_box = QGroupBox("视频版本（同一集的不同版本）", splitter)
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
        self.move_up_btn = QPushButton("上移", list_box)
        self.move_up_btn.setToolTip("调整顺序")
        self.move_up_btn.clicked.connect(lambda: self._move_selected(-1))
        self.move_down_btn = QPushButton("下移", list_box)
        self.move_down_btn.clicked.connect(lambda: self._move_selected(1))
        for btn in (self.add_files_btn, self.add_folder_btn, self.remove_btn,
                    self.clear_btn, self.move_up_btn, self.move_down_btn):
            button_row.addWidget(btn)
        button_row.addStretch(1)
        self.count_label = QLabel("共 0 个版本", list_box)
        self.count_label.setObjectName("count")
        button_row.addWidget(self.count_label)
        list_layout.addLayout(button_row)

        self.table = QTableWidget(0, len(JOB_COLUMNS), list_box)
        self.table.setHorizontalHeaderLabels(JOB_COLUMNS)
        for col, tip in JOB_TIPS.items():
            header_item = self.table.horizontalHeaderItem(col)
            if header_item is not None:
                header_item.setToolTip(tip)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.table.setWordWrap(False)
        self.table.setSortingEnabled(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(False)
        header.setHighlightSections(False)
        self.table.setColumnWidth(JCOL_SERIAL, 56)
        self.table.setColumnWidth(JCOL_NAME, 260)
        self.table.setColumnWidth(JCOL_STATE, 84)
        self.table.setColumnWidth(JCOL_FPS, 84)
        self.table.setColumnWidth(JCOL_DURATION, 92)
        self.table.setColumnWidth(JCOL_START, 92)
        self.table.setColumnWidth(JCOL_GEOMETRY, 130)
        self.table.setColumnWidth(JCOL_PATH, 300)
        self.table.setColumnWidth(JCOL_LABEL, 180)
        self.table.setColumnHidden(JCOL_PATH, True)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.itemChanged.connect(self._on_item_changed)
        list_layout.addWidget(self.table, 1)
        self.table.installEventFilter(self)
        self.table.setAcceptDrops(False)
        splitter.addWidget(list_box)

        # ---- 设置
        settings_box = QGroupBox("取帧设置", splitter)
        form = QGridLayout(settings_box)
        form.setContentsMargins(12, 4, 12, 6)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)
        form.setColumnStretch(1, 1)

        # 行 0：取帧参数（截几个点 / 随机挑点 / 手动填点 / 查找半径 / 并发数）
        form.addWidget(QLabel("截几个点", settings_box), 0, 0)
        row0 = QHBoxLayout()
        row0.setSpacing(8)
        self.count_spin = QSpinBox(settings_box)
        self.count_spin.setRange(1, 200)
        self.count_spin.setValue(max(1, self.settings.modea_count or 3))
        self.count_spin.setFixedWidth(70)
        self.count_spin.setToolTip("截取点数量")
        row0.addWidget(self.count_spin)

        row0.addSpacing(10)
        self.random_check = QCheckBox("随机挑点", settings_box)
        self.random_check.setChecked(bool(self.settings.modea_random))
        self.random_check.setToolTip("每次随机换一批截取点")
        row0.addWidget(self.random_check)

        row0.addSpacing(10)
        row0.addWidget(QLabel("手动填点", settings_box))
        self.manual_edit = QLineEdit(self.settings.modea_manual, settings_box)
        self.manual_edit.setPlaceholderText("留空自动挑点，如 1:23.5")
        self.manual_edit.setToolTip("分:秒，如 1:23.5；多个用分号分隔")
        self.manual_edit.setMinimumWidth(160)
        row0.addWidget(self.manual_edit, 1)

        row0.addSpacing(12)
        row0.addWidget(QLabel("查找半径", settings_box))
        self.radius_spin = QDoubleSpinBox(settings_box)
        self.radius_spin.setRange(0.2, 30.0)
        self.radius_spin.setSingleStep(0.1)
        self.radius_spin.setDecimals(1)
        self.radius_spin.setValue(max(0.2, float(self.settings.modea_radius or 0.5)))
        self.radius_spin.setFixedWidth(96)
        self.radius_spin.setPrefix("±")
        self.radius_spin.setSuffix(" 秒")
        self.radius_spin.setToolTip(
            "各版本在此范围内找最佳帧，对齐不可信时自动放宽")
        row0.addWidget(self.radius_spin)

        row0.addSpacing(12)
        row0.addWidget(QLabel("并发数", settings_box))
        self.workers_spin = QSpinBox(settings_box)
        self.workers_spin.setRange(1, 32)
        self.workers_spin.setValue(
            max(1, self.settings.modea_workers or pipeline.DEFAULT_WORKERS))
        self.workers_spin.setFixedWidth(52)
        self.workers_spin.setToolTip(
            "同时比对、导出几个版本\n"
            "机械硬盘建议 2–3，固态硬盘可到 6–8")
        row0.addWidget(self.workers_spin)
        form.addLayout(row0, 0, 1)

        # 行 1：HDR 色调映射 / HDR10 映射 / SDR 亮度
        form.addWidget(QLabel("HDR 色调映射", settings_box), 1, 0)
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.tonemap_combo = QComboBox(settings_box)
        for label, value in TONEMAP_CHOICES:
            self.tonemap_combo.addItem(label, value)
        index = self.tonemap_combo.findData(bool(self.settings.tonemap_auto))
        self.tonemap_combo.setCurrentIndex(index if index >= 0 else 0)
        self.tonemap_combo.setToolTip("自动：HDR 片源映射到 SDR；关闭：按原始色值")
        self.tonemap_combo.setFixedWidth(112)
        row1.addWidget(self.tonemap_combo)

        # HDR10 转换方式：对齐 MPC VR 的「方式」下拉，目前提供元数据与固定值
        row1.addSpacing(8)
        row1.addWidget(QLabel("HDR10 映射", settings_box))
        self.hdr_method_combo = QComboBox(settings_box)
        self.hdr_method_combo.addItem("元数据 (Spline)", ff.HDR_METHOD_METADATA)
        self.hdr_method_combo.addItem("固定值 (Hable)", ff.HDR_METHOD_FIXED)
        wanted = ff.normalize_hdr_method(self.settings.modea_hdr_method)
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
        row1.addSpacing(8)
        row1.addWidget(QLabel("SDR 亮度(尼特)", settings_box))
        self.sdr_spin = QSpinBox(settings_box)
        self.sdr_spin.setRange(ff.SDR_NITS_MIN, ff.SDR_NITS_MAX)
        self.sdr_spin.setSingleStep(5)
        self.sdr_spin.setValue(int(ff.normalize_sdr_nits(self.settings.modea_sdr_nits)))
        self.sdr_spin.setFixedWidth(64)
        self.sdr_spin.setToolTip(
            "SDR 目标显示亮度（尼特），对应 PotPlayer「SDR 显示器亮度」/ MPC「SDR 亮度」\n"
            "默认 100；数值越大成片越暗、越小越亮（50–300）\n"
            "HDR10 按左侧所选方式（元数据 Spline / 固定值 Hable）映射；HLG 走 ffmpeg；关闭映射时不可调\n"
            "Dolby Vision 全部走 libplacebo DV 链，不受此亮度影响")
        row1.addWidget(self.sdr_spin)
        row1.addStretch(1)
        form.addLayout(row1, 1, 1)

        # 行 2：输出画布（统一输出尺寸 + 目标尺寸 + 补边方式）
        form.addWidget(QLabel("输出画布", settings_box), 2, 0)
        row_canvas = QHBoxLayout()
        row_canvas.setSpacing(8)
        self.canvas_check = QCheckBox("统一输出尺寸", settings_box)
        self.canvas_check.setChecked(bool(self.settings.modea_canvas))
        self.canvas_check.setToolTip("把各版本导出成同一尺寸")
        row_canvas.addWidget(self.canvas_check)

        self.canvas_combo = QComboBox(settings_box)
        for label, size in CANVAS_CHOICES:
            self.canvas_combo.addItem(label, size)
        # findData 对 tuple 类型的 itemData 匹配不可靠（PySide6 实测返回 -1），
        # 这里按值逐个比对，保证上次选的尺寸重启后能还原。
        wanted = tuple(self.settings.modea_canvas_size or (3840, 2160))
        idx = next((i for i in range(self.canvas_combo.count())
                    if tuple(self.canvas_combo.itemData(i)) == wanted), 0)
        self.canvas_combo.setCurrentIndex(idx)
        # 按内容自适应宽度：QSS 给下拉框加了内边距，写死宽度会截断文字
        self.canvas_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.canvas_combo.setMinimumWidth(self.canvas_combo.sizeHint().width())
        self.canvas_combo.setToolTip("统一后的目标尺寸")

        row_canvas.addWidget(self.canvas_combo)

        row_canvas.addSpacing(12)
        # 比例对不上画布时怎么处理，用下拉框直说结果，避免「保留黑边」这种反向表述
        self.fit_combo = QComboBox(settings_box)
        for label, keep in FIT_CHOICES:
            self.fit_combo.addItem(label, keep)
        self.fit_combo.setCurrentIndex(0 if not self.settings.modea_keep_bars else 1)
        self.fit_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.fit_combo.setMinimumWidth(self.fit_combo.sizeHint().width())
        self.fit_combo.setToolTip(
            "裁黑边：放大铺满画布，多余部分裁掉\n"
            "补黑边：整幅保留，四周补黑边（模拟截屏）")
        row_canvas.addWidget(self.fit_combo)
        row_canvas.addStretch(1)
        form.addLayout(row_canvas, 2, 1)

        # 行 3：输出路径 + 输出结构（同一行左右分区）
        form.addWidget(QLabel("输出路径", settings_box), 3, 0)
        row_path = QHBoxLayout()
        row_path.setSpacing(8)
        self.output_edit = QLineEdit(self.settings.modea_output, settings_box)
        self.output_edit.setPlaceholderText("留空则输出到第一个版本所在目录的「同一帧」文件夹")
        row_path.addWidget(self.output_edit, 1)
        self.browse_btn = QPushButton("浏览…", settings_box)
        self.browse_btn.setFixedWidth(112)
        self.browse_btn.clicked.connect(self._choose_output)
        row_path.addWidget(self.browse_btn)
        self.open_output_btn = QPushButton("打开", settings_box)
        self.open_output_btn.setFixedWidth(72)
        self.open_output_btn.clicked.connect(self._open_output_dir)
        row_path.addWidget(self.open_output_btn)

        row_path.addSpacing(12)
        self.subfolder_check = QCheckBox("每个时间点建立文件夹", settings_box)
        self.subfolder_check.setChecked(bool(self.settings.modea_subfolders))
        self.subfolder_check.setToolTip(
            "勾选：每个时间点一个文件夹\n"
            "不勾：图片平铺，文件名加 point-01_ 前缀")
        self.subfolder_check.toggled.connect(self._update_subfolder_hint)
        row_path.addWidget(self.subfolder_check)
        self.subfolder_hint = QLabel("", settings_box)
        self.subfolder_hint.setObjectName("status")
        row_path.addWidget(self.subfolder_hint)
        form.addLayout(row_path, 3, 1)
        self._update_subfolder_hint()

        # 行 4：完成后打开 + 分析 / 出图 / 取消
        self.analyze_btn = QPushButton("分析并截图", settings_box)
        self.analyze_btn.setObjectName("primary")
        self.analyze_btn.setFixedWidth(132)
        self.analyze_btn.setDefault(True)
        self.analyze_btn.setToolTip("分析 → 对齐 → 挑点 → 出图（F5）")
        self.analyze_btn.clicked.connect(self._start)

        self.reanalyze_btn = QPushButton("只分析", settings_box)
        self.reanalyze_btn.setFixedWidth(96)
        self.reanalyze_btn.setToolTip("只分析不出图")
        self.reanalyze_btn.clicked.connect(lambda: self._start(analyze_only=True))

        self.cancel_btn = QPushButton("取消", settings_box)
        self.cancel_btn.setFixedWidth(72)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)

        self.open_when_done_check = QCheckBox("完成后打开输出目录", settings_box)
        self.open_when_done_check.setChecked(self.settings.open_when_done)
        self.open_when_done_check.setToolTip("完成后打开输出目录")

        row_actions = QHBoxLayout()
        row_actions.setSpacing(8)
        row_actions.addWidget(self.open_when_done_check)
        row_actions.addStretch(1)
        row_actions.addWidget(self.reanalyze_btn)
        row_actions.addWidget(self.analyze_btn)
        row_actions.addWidget(self.cancel_btn)
        form.addLayout(row_actions, 4, 1)
        # 设置区高度固定成内容高度，不参与上下拉伸——否则窗口一变高，
        # 多出来的空间会跑到设置区里留一片空白，列表和结果表反而被压扁。
        settings_box.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        splitter.addWidget(settings_box)

        # ---- 切点表 + 日志
        result_box = QWidget(splitter)
        result_layout = QVBoxLayout(result_box)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_layout.setSpacing(6)

        self.summary_label = QLabel("尚未分析", result_box)
        self.summary_label.setObjectName("status")
        self.summary_label.setWordWrap(True)
        result_layout.addWidget(self.summary_label)

        self.group_table = QTableWidget(0, len(GROUP_COLUMNS), result_box)
        self.group_table.setHorizontalHeaderLabels(GROUP_COLUMNS)
        for col, tip in GROUP_TIPS.items():
            header_item = self.group_table.horizontalHeaderItem(col)
            if header_item is not None:
                header_item.setToolTip(tip)
        self.group_table.verticalHeader().setVisible(False)
        self.group_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.group_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.group_table.setWordWrap(False)
        gh = self.group_table.horizontalHeader()
        gh.setSectionResizeMode(QHeaderView.Interactive)
        gh.setSectionResizeMode(GCOL_PTS, QHeaderView.Stretch)
        gh.setStretchLastSection(False)
        gh.setHighlightSections(False)
        self.group_table.setColumnWidth(GCOL_SERIAL, 60)
        self.group_table.setColumnWidth(GCOL_TIME, 110)
        self.group_table.setColumnWidth(GCOL_HITS, 90)
        self.group_table.setColumnWidth(GCOL_PTS, 460)
        self.group_table.setColumnWidth(GCOL_STATE, 130)
        self.group_table.verticalHeader().setDefaultSectionSize(26)
        result_layout.addWidget(self.group_table, 3)

        self.log_view = QPlainTextEdit(result_box)
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        self.log_view.setPlaceholderText("分析进度、各版本对齐结果和每个点的帧号都会记在这里")
        result_layout.addWidget(self.log_view, 2)
        splitter.addWidget(result_box)

        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 0)
        splitter.setStretchFactor(2, 5)
        # 只保留能看清少量行的下限；写死 6 行高度会把窗口最小高度顶到 900+，
        # 导致窗口无法上下拉伸。初始高度由下面的 setSizes 保证。
        self.table.setMinimumHeight(60)
        self.group_table.setMinimumHeight(60)
        self.log_view.setMinimumHeight(40)
        settings_height = settings_box.sizeHint().height()
        splitter.setSizes([440, settings_height, 360])

        # ---- 底部进度 + 状态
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

        # 设置改动即存
        for signal in (
            self.count_spin.valueChanged,
            self.random_check.toggled, self.manual_edit.textChanged,
            self.tonemap_combo.currentIndexChanged,
            self.hdr_method_combo.currentIndexChanged,
            self.sdr_spin.valueChanged,
            self.radius_spin.valueChanged,
            self.workers_spin.valueChanged,
            self.open_when_done_check.toggled,
            self.output_edit.textChanged,
            self.canvas_combo.currentIndexChanged,
            self.fit_combo.currentIndexChanged,
            self.subfolder_check.toggled,
        ):
            signal.connect(self._schedule_settings)
        self.tonemap_combo.currentIndexChanged.connect(self._on_tonemap_changed)
        self._on_tonemap_changed()
        self.canvas_check.toggled.connect(self._on_canvas_changed)
        self._on_canvas_changed()

    def _build_actions(self) -> None:
        def add(action: QAction) -> None:
            action.setShortcutContext(Qt.WidgetWithChildrenShortcut)
            self.addAction(action)

        start = QAction("分析并截图", self)
        start.setShortcut("F5")
        start.triggered.connect(lambda: self._start())
        add(start)

        add_file = QAction("添加文件", self)
        add_file.setShortcut(QKeySequence.Open)
        add_file.triggered.connect(self._choose_files)
        add(add_file)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._autofit_name_column()

    def eventFilter(self, obj, event):  # noqa: N802
        if obj is self.table and event.type() == QEvent.Resize:
            self._autofit_name_column()
        return super().eventFilter(obj, event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._autofit_done:
            self._autofit_done = True
            QTimer.singleShot(0, self._autofit_name_column)

    # ------------------------------------------------------------ 版本列表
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

    def _on_path_input_enter(self) -> None:
        paths = split_path_text(self.path_input.text())
        if not paths:
            return
        self._add_paths(paths)
        self.path_input.clear()

    def _choose_files(self) -> None:
        start_dir = self.settings.last_input_dir or str(Path.home())
        pattern = ("视频文件 (" + " ".join(f"*{ext}" for ext in sorted(VIDEO_EXTENSIONS))
                   + ");;所有文件 (*.*)")
        files, _ = QFileDialog.getOpenFileNames(self, "选择视频版本", start_dir, pattern)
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
            self._append_log(f"已添加 {added} 个版本")
            self._invalidate()
        self._refresh_table()
        self._start_probe([p for p in self._paths if p not in self._info])

    # ------------------------------------------------------------ 探测
    def _start_probe(self, videos: list[str] | None = None) -> None:
        """后台逐个 ffprobe，把帧率/时长/起点/画幅先填上。"""
        if self._closing:
            return
        targets = videos if videos is not None else [
            p for p in self._paths if p not in self._info]
        targets = [p for p in targets
                   if p not in self._info and p not in self._probe_errors]
        if not targets or not ff.ffprobe_path():
            return
        if self._probe_running():
            # 已有探测在跑，等它结束后再补一次
            QTimer.singleShot(400, lambda: self._start_probe(videos))
            return
        self._append_log("正在读取 %d 个文件的信息…" % len(targets))
        worker = ProbeWorker(targets, self)
        worker.probed.connect(self._on_probed)
        worker.failed.connect(self._on_probe_failed)
        # 只接 finished：done 在 run() 里发、finished 在线程收尾时发，
        # 两个都接会走两遍清理
        worker.finished.connect(self._on_probe_done)
        self._probe_worker = worker
        worker.start()

    def _probe_running(self) -> bool:
        worker = self._probe_worker
        if worker is None:
            return False
        try:
            return worker.isRunning()
        except RuntimeError:      # C++ 对象已被销毁
            self._probe_worker = None
            return False

    def _on_probed(self, path: str, info) -> None:
        self._info[path] = info
        self._probe_errors.pop(path, None)
        self._refresh_probe_cells()

    def _on_probe_failed(self, path: str, message: str) -> None:
        self._probe_errors[path] = message
        self._refresh_probe_cells()

    def _on_probe_done(self) -> None:
        worker = self._probe_worker
        self._probe_worker = None
        if worker is not None:
            try:
                worker.deleteLater()
            except RuntimeError:
                pass
        # 这一轮跑完时又拖进了新文件，补一轮
        pending = [p for p in self._paths
                   if p not in self._info and p not in self._probe_errors]
        if pending and not self._closing:
            QTimer.singleShot(0, lambda: self._start_probe(pending))

    def _refresh_probe_cells(self) -> None:
        """只重画信息列，不重建整张表（避免打断正在编辑的命名标识）。"""
        # 分析结果比探测更权威，别让晚到的探测把「不可用」盖回去
        if self._summaries:
            return
        self.table.setUpdatesEnabled(False)
        self.table.blockSignals(True)
        try:
            for row, path in enumerate(self._paths):
                if row >= self.table.rowCount():
                    break
                self._fill_info_cells(row, path)
        finally:
            self.table.blockSignals(False)
        self.table.setUpdatesEnabled(True)

    def _fill_info_cells(self, row: int, path: str) -> None:
        info = self._info.get(path)
        error = self._probe_errors.get(path)
        if info is not None:
            texts = info_texts(info)
        elif error:
            texts = error_texts(error)
        else:
            texts = info_texts(None)
        for col, key in ((JCOL_STATE, "state"), (JCOL_FPS, "fps"),
                         (JCOL_DURATION, "duration"), (JCOL_START, "start"),
                         (JCOL_GEOMETRY, "geometry")):
            self._set_cell(row, col, texts[key])
        if info is not None:
            self._set_cell_color(row, JCOL_STATE, "#1a7f37")
            item = self.table.item(row, JCOL_STATE)
            if item is not None:
                item.setToolTip("")
        elif error:
            self._set_cell_color(row, JCOL_STATE, "#c0392b")
            item = self.table.item(row, JCOL_STATE)
            if item is not None:
                item.setToolTip(error)
        else:
            item = self.table.item(row, JCOL_STATE)
            if item is not None:
                item.setToolTip("")

    def _remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows:
            return
        for row in rows:
            if 0 <= row < len(self._paths):
                path = self._paths.pop(row)
                self._info.pop(path, None)
                self._probe_errors.pop(path, None)
        self._invalidate()
        self._refresh_table()

    def _clear_list(self) -> None:
        if not self._paths:
            return
        self._paths.clear()
        self._info.clear()
        self._probe_errors.clear()
        self._invalidate()
        self._refresh_table()

    def _move_selected(self, delta: int) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows:
            return
        if delta < 0 and rows[0] == 0:
            return
        if delta > 0 and rows[-1] >= len(self._paths) - 1:
            return
        targets = list(range(len(self._paths)))
        ordered = rows if delta < 0 else list(reversed(rows))
        for row in ordered:
            new_row = row + delta
            targets[row], targets[new_row] = targets[new_row], targets[row]
        self._paths = [self._paths[i] for i in targets]
        self._invalidate()
        self._refresh_table()
        for row in ordered:
            self.table.selectRow(row + delta)

    def _invalidate(self) -> None:
        """版本列表变了，之前的分析结果全部作废。"""
        self._points = []
        self._summaries = []
        self.group_table.setRowCount(0)
        self.summary_label.setText("尚未分析")

    def _refresh_table(self) -> None:
        self.table.setUpdatesEnabled(False)
        # 填充期间屏蔽 itemChanged，否则每行都会触发一次「标识被改动」
        self.table.blockSignals(True)
        try:
            self._fill_rows()
        finally:
            self.table.blockSignals(False)
        self.table.setUpdatesEnabled(True)
        self.count_label.setText(f"共 {len(self._paths)} 个版本")
        busy = self._worker is not None
        self.analyze_btn.setEnabled(len(self._paths) >= 2 and not busy)
        self.reanalyze_btn.setEnabled(len(self._paths) >= 2 and not busy)
        self._autofit_name_column()

    def _fill_rows(self) -> None:
        self.table.setRowCount(len(self._paths))
        width = max(2, len(str(max(1, len(self._paths)))))
        for row, path in enumerate(self._paths):
            item = QTableWidgetItem(str(row + 1).zfill(width))
            item.setTextAlignment(Qt.AlignCenter)
            item.setForeground(QColor("#8a929e"))
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(row, JCOL_SERIAL, item)
            name = Path(path).name
            item = QTableWidgetItem(name)
            item.setToolTip(path)
            item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(row, JCOL_NAME, item)
            for col in (JCOL_STATE, JCOL_FPS, JCOL_DURATION,
                        JCOL_START, JCOL_GEOMETRY):
                cell = QTableWidgetItem("…")
                cell.setTextAlignment(Qt.AlignCenter)
                cell.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(row, col, cell)
            # 已经探测过的文件直接填真值，不用等分析
            self._fill_info_cells(row, path)
            item = QTableWidgetItem(path)
            item.setForeground(QColor("#7c8593"))
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(row, JCOL_PATH, item)
            self._fill_label_cell(row, path)

    def _autofit_name_column(self) -> None:
        used = sum(self.table.columnWidth(c) for c in range(len(JOB_COLUMNS))
                   if c != JCOL_NAME and not self.table.isColumnHidden(c))
        width = self.table.viewport().width() - used
        if width > 0:
            self.table.setColumnWidth(JCOL_NAME, max(180, width))

    def _on_selection_changed(self) -> None:
        has = bool(self.table.selectedIndexes())
        self.remove_btn.setEnabled(has)
        self.move_up_btn.setEnabled(has)
        self.move_down_btn.setEnabled(has)

    # ------------------------------------------------------------ 命名标识
    def _label_key(self, path: str) -> str:
        return os.path.normcase(os.path.abspath(path))

    def _fill_label_cell(self, row: int, path: str) -> None:
        """命名标识列：可编辑，留空显示灰色的视频文件名占位。"""
        label = self._labels.get(self._label_key(path), "")
        item = QTableWidgetItem(label)
        item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable)
        if label:
            item.setToolTip(label)
            item.setForeground(QColor("#1f2430"))
        else:
            item.setToolTip("留空就用视频文件名：" + Path(path).stem)
            item.setForeground(QColor("#7c8593"))
        self.table.setItem(row, JCOL_LABEL, item)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item is None or item.column() != JCOL_LABEL:
            return
        row = item.row()
        if not 0 <= row < len(self._paths):
            return
        path = self._paths[row]
        text = sanitize_field(item.text())
        key = self._label_key(path)
        if text:
            self._labels[key] = text
        else:
            self._labels.pop(key, None)
        # 回写清理后的文本（非法字符会被换成下划线），期间屏蔽信号避免递归
        self.table.blockSignals(True)
        try:
            self._fill_label_cell(row, path)
        finally:
            self.table.blockSignals(False)
        self._schedule_settings()

    def row_label(self, path: str) -> str:
        """这一行的命名标识；没填就返回空串（导出时退回文件名）。"""
        return self._labels.get(self._label_key(path), "")

    # ------------------------------------------------------------ 结果表
    def _fill_summaries(self, summaries) -> None:
        self._summaries = list(summaries or [])
        # 先清掉上一轮的基准标记，避免换了基准后旧行还留着蓝底
        for row in range(min(len(self._summaries), len(self._paths))):
            self._mark_reference(row, False)
        for row, summary in enumerate(self._summaries):
            if row >= len(self._paths):
                break
            if summary.error:
                self._set_cell(row, JCOL_STATE, "不可用")
                self._set_cell_color(row, JCOL_STATE, "#c0392b")
                for col in (JCOL_FPS, JCOL_DURATION, JCOL_START, JCOL_GEOMETRY):
                    self._set_cell(row, col, "—")
                item = self.table.item(row, JCOL_STATE)
                if item is not None:
                    item.setToolTip(summary.error)
                continue
            self._set_cell(row, JCOL_STATE, "可用")
            self._set_cell_color(row, JCOL_STATE, "#1a7f37")
            self._set_cell(row, JCOL_FPS, ("%g" % summary.fps) if summary.fps else "—")
            self._set_cell(row, JCOL_DURATION, _hms(summary.duration))
            self._set_cell(row, JCOL_START, f"{summary.start_time:.3f}s")
            self._set_cell(row, JCOL_GEOMETRY, summary.geometry)
            self._mark_reference(row, summary.is_ref)

        ok_count = sum(1 for s in self._summaries if not s.error)
        self.count_label.setText(
            f"共 {len(self._paths)} 个版本，其中 {ok_count} 个可用")
        for summary in self._summaries:
            if summary.error:
                self._append_log(f"✗ {Path(summary.path).name}：{summary.error}")

    def _mark_reference(self, row: int, is_ref: bool) -> None:
        """标出基准版：序号后加蓝点 + 整行淡蓝底，文件名保持原样。"""
        if not 0 <= row < self.table.rowCount():
            return
        path = self._paths[row] if row < len(self._paths) else ""
        width = max(2, len(str(max(1, len(self._paths)))))
        serial = self.table.item(row, JCOL_SERIAL)
        if serial is not None:
            number = str(row + 1).zfill(width)
            serial.setText(f"{number} ●" if is_ref else number)
            serial.setForeground(QColor("#1a73e8" if is_ref else "#8a929e"))
        name_item = self.table.item(row, JCOL_NAME)
        if name_item is not None:
            name_item.setToolTip(
                path + ("\n\n基准版：其他版本都以它对齐时间" if is_ref else ""))
            name_item.setForeground(QColor("#1a73e8" if is_ref else "#1f2430"))
        fill = QColor("#eef4fe") if is_ref else None
        for col in range(self.table.columnCount()):
            item = self.table.item(row, col)
            if item is None:
                continue
            if fill is None:
                item.setData(Qt.BackgroundRole, None)
            else:
                item.setBackground(fill)

    def _set_cell(self, row: int, col: int, text: str) -> None:
        item = self.table.item(row, col)
        if item is None:
            item = QTableWidgetItem()
            item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, col, item)
        item.setText(text)

    def _set_cell_color(self, row: int, col: int, color: str) -> None:
        item = self.table.item(row, col)
        if item is not None:
            item.setForeground(QColor(color))

    def _ref_fps(self) -> float:
        """基准版的帧率；还没探测出来时返回 0（frame_of 会按 25 算）。"""
        for summary in self._summaries:
            if not summary.error and getattr(summary, "is_ref", False):
                return summary.fps or 0.0
        return 0.0

    def _fill_points(self, points) -> None:
        self._points = list(points or [])
        self.group_table.setUpdatesEnabled(False)
        self.group_table.setRowCount(len(self._points))
        for row, point in enumerate(self._points):
            found = sum(1 for h in point.hits if h.found)
            total = len(point.hits)

            item = QTableWidgetItem(str(point.index))
            item.setTextAlignment(Qt.AlignCenter)
            item.setForeground(QColor("#8a929e"))
            self.group_table.setItem(row, GCOL_SERIAL, item)

            item = QTableWidgetItem(_hms(point.ref_pts, ms=True))
            item.setTextAlignment(Qt.AlignCenter)
            item.setToolTip(
                "基准版第 %d 帧（%s）\n镜头切换处，截到的是新镜头的第一帧。"
                % (frame_of(point.ref_pts, self._ref_fps()),
                   _hms(point.ref_pts, ms=True)))
            self.group_table.setItem(row, GCOL_TIME, item)

            item = QTableWidgetItem(f"{found}/{total}")
            item.setTextAlignment(Qt.AlignCenter)
            full = total >= 2 and found == total
            if full:
                item.setForeground(QColor("#1a7f37"))
            elif found >= 2:
                item.setForeground(QColor("#b8860b"))
            else:
                item.setForeground(QColor("#c0392b"))
            self.group_table.setItem(row, GCOL_HITS, item)

            parts: list[str] = []
            for i, hit in enumerate(point.hits):
                short = f"V{i + 1}"
                if not hit.found:
                    parts.append(f"{short} —")
                    continue
                fps = hit.version.info.fps if hit.version.info else 0.0
                # 默认只写落点，相似度低到需要留意时才跟在后面，
                # 否则 6 个版本一行放不下（完整数据在悬停提示里）
                text = f"{short} {_frame_label(hit.pts, fps)}"
                if hit.score < SAME_FRAME:
                    text += f"({hit.score:.2f})"
                parts.append(text)
            item = QTableWidgetItem("  ".join(parts))
            item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            item.setToolTip("\n".join(
                f"{h.version.name}: "
                + (f"{_hms(h.pts, ms=True)}  "
                   f"{_frame_label(h.pts, h.version.info.fps if h.version.info else 0.0)}  "
                   f"{h.score:.4f}  {h.status}"
                   + (f"  [{h.note}]" if h.note else "") if h.found else h.status)
                for h in point.hits))
            self.group_table.setItem(row, GCOL_PTS, item)

            state = ("全部找到" if full
                     else ("部分找到" if found >= 2 else "缺版本"))
            item = QTableWidgetItem(state)
            item.setTextAlignment(Qt.AlignCenter)
            if full:
                item.setForeground(QColor("#1a7f37"))
            self.group_table.setItem(row, GCOL_STATE, item)
        self.group_table.setUpdatesEnabled(True)

    # ------------------------------------------------------------ 运行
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
        on = bool(self.tonemap_combo.currentData())
        editable = on and self.tonemap_combo.isEnabled()
        self.sdr_spin.setEnabled(editable)
        self.hdr_method_combo.setEnabled(editable)

    def _update_subfolder_hint(self, *_args) -> None:
        if self.subfolder_check.isChecked():
            self.subfolder_hint.setText("point-01_22691,25/版本名_22691,25.png")
        else:
            self.subfolder_hint.setText("point-01_版本名_22691,25.png")

    def _output_dir_for(self, first_video: str) -> str:
        text = self.output_edit.text().strip().strip('"')
        if text:
            return str(Path(text).expanduser())
        return str(Path(first_video).parent / "同一帧")

    def _parse_manual(self) -> list[float] | None:
        text = self.manual_edit.text().strip()
        if not text:
            return []
        values: list[float] = []
        for chunk in text.replace("\n", ";").replace("，", ";").replace(",", ";").split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            seconds = _parse_time(chunk)
            if seconds is None:
                QMessageBox.warning(
                    self, "时间点有误",
                    f"看不懂这个时间点：{chunk}\n\n"
                    "格式「分:秒」，如 1:23.5 表示 1 分 23.5 秒；\n"
                    "也可写 95（秒）或 1:02:35.5（时:分:秒）。",
                )
                return None
            values.append(seconds)
        return values

    def _start(self, analyze_only: bool = False) -> None:
        if self._worker is not None:
            return
        if len(self._paths) < 2:
            QMessageBox.information(self, "版本不够", "至少需要 2 个版本才能比对")
            return
        if not ff.ffmpeg_path() or not ff.ffprobe_path():
            QMessageBox.critical(
                self, "缺少 ffmpeg",
                "未找到 ffmpeg/ffprobe。\n\n请安装 ffmpeg 并加入 PATH，"
                "或把 ffmpeg.exe、ffprobe.exe 放到程序所在目录。",
            )
            return

        manual = self._parse_manual()
        if manual is None:
            return

        output_dir = self._output_dir_for(self._paths[0])
        seed = None if self.random_check.isChecked() else 20261206
        count = len(manual) if manual else self.count_spin.value()

        self.log_view.clear()
        self._append_log(
            f"开始{'分析' if analyze_only else '分析并截图'}："
            f"{len(self._paths)} 个版本，{count} 个点")
        if manual:
            self._append_log("按手动填的时间点，取最近的镜头切换处："
                             + "、".join(_hms(v) for v in manual))
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self._open_when_done = bool(
            self.open_when_done_check.isChecked() and not analyze_only)

        worker = ModeAWorker(
            paths=self._paths,
            count=count,
            seed=seed,
            analyze_only=analyze_only,
            output_root="" if analyze_only else output_dir,
            tonemap=bool(self.tonemap_combo.currentData()),
            sdr_nits=int(self.sdr_spin.value()),
            hdr_method=self.hdr_method_combo.currentData() or ff.HDR_METHOD_METADATA,
            manual_times=manual,
            radius=float(self.radius_spin.value()),
            workers=int(self.workers_spin.value()),
            canvas=self._canvas_size(),
            keep_bars=bool(self.fit_combo.currentData()),
            subfolders=bool(self.subfolder_check.isChecked()),
            labels={p: self.row_label(p) for p in self._paths},
            parent=self,
        )
        worker.phase.connect(self._on_phase)
        worker.log.connect(self._append_log)
        worker.progress.connect(self._on_progress)
        worker.analysis_done.connect(self._on_analysis_done)
        worker.points_ready.connect(self._on_points_ready)
        worker.finished_with.connect(self._on_finished)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        self._set_running(True)
        worker.start()

    def _cancel(self) -> None:
        if self._worker is None:
            return
        self._worker.cancel()
        self.cancel_btn.setEnabled(False)
        self.status_label.setText("正在取消…")
        self._append_log("已请求取消，正在收尾…")

    def _set_running(self, running: bool) -> None:
        busy = len(self._paths) >= 2 and not running
        self.analyze_btn.setEnabled(busy)
        self.reanalyze_btn.setEnabled(busy)
        self.cancel_btn.setEnabled(running)
        for widget in (self.add_files_btn, self.add_folder_btn, self.remove_btn,
                       self.clear_btn, self.add_input_btn, self.path_input,
                       self.move_up_btn, self.move_down_btn, self.browse_btn,
                       self.open_output_btn, self.count_spin, self.manual_edit,
                       self.random_check,
                       self.tonemap_combo, self.hdr_method_combo,
                       self.sdr_spin, self.output_edit,
                       self.radius_spin, self.workers_spin,
                       self.open_when_done_check,
                       self.canvas_check, self.canvas_combo, self.fit_combo,
                       self.subfolder_check):
            widget.setEnabled(not running)
        if not running:
            self._on_canvas_changed()
        self._on_tonemap_changed()
        self.table.setEditTriggers(
            QAbstractItemView.NoEditTriggers if running
            else QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.progress.setVisible(running)
        if running:
            self.status_label.setText("正在处理…")

    def _on_phase(self, text: str) -> None:
        self.status_label.setText(text)

    def _on_progress(self, done: int, total: int, action: str) -> None:
        if total > 0 and done >= 0:
            self.progress.setMaximum(max(1, total))
            self.progress.setValue(min(done, total))
        self.status_label.setText(action)

    def _on_analysis_done(self, summaries) -> None:
        self._fill_summaries(summaries)
        ok = sum(1 for s in summaries if not s.error)
        self.summary_label.setText(f"已就绪 {ok} 个版本")

    def _on_points_ready(self, points) -> None:
        self._fill_points(points)
        full = sum(1 for p in points if p.all_found)
        self.summary_label.setText(
            f"定位完成：{len(points)} 个时间点，{full} 个所有版本都找到了")

    def _on_finished(self, result) -> None:
        self._worker = None
        self._set_running(False)
        if result is None:
            self.status_label.setText("结束（未产出图片）")
            return
        points = result.get("points") or []
        files = result.get("files") or []
        self.progress.setValue(self.progress.maximum())
        if files:
            self.status_label.setText(f"完成：{len(points)} 个点，导出 {len(files)} 张图")
        else:
            self.status_label.setText(f"完成：{len(points)} 个点（只分析，未出图）")
        self._append_log(f"基准版：{result['reference'].name}")
        ref_fps = result["reference"].info.fps if result["reference"].info else 0.0
        for v in result["versions"]:
            fps = v.info.fps if getattr(v, "info", None) else ref_fps
            self._append_log("  %s  差 %+d 帧  %s" % (
                v.name, round(v.offset * (fps or ref_fps or 25.0)),
                "可信" if v.offset_ok else "存疑"))
        if self._open_when_done and files:
            open_directory(result["out_dir"])

    # ------------------------------------------------------------ 杂项
    def _append_log(self, message: str) -> None:
        self.log_view.appendPlainText(message)

    def _choose_output(self) -> None:
        start_dir = (self.output_edit.text().strip()
                     or self.settings.last_input_dir or str(Path.home()))
        folder = QFileDialog.getExistingDirectory(self, "选择输出目录", start_dir)
        if folder:
            # 显示成 Windows 习惯的反斜杠，和资源管理器里看到的一致
            self.output_edit.setText(os.path.normpath(folder))

    def _open_output_dir(self) -> None:
        text = self.output_edit.text().strip()
        if not text and self._paths:
            text = self._output_dir_for(self._paths[0])
        if not text:
            QMessageBox.information(self, "输出路径为空", "请先指定输出路径")
            return
        path = Path(text)
        if not path.exists():
            QMessageBox.information(self, "目录不存在", f"目录不存在：\n{path}")
            return
        open_directory(str(path))

    def _schedule_settings(self, *_args) -> None:
        self._settings_timer.start()

    def _persist_settings(self) -> None:
        self._settings_timer.stop()
        data = self.settings
        data.modea_count = int(self.count_spin.value())
        data.modea_random = self.random_check.isChecked()
        data.modea_manual = self.manual_edit.text()
        data.modea_output = self.output_edit.text()
        data.modea_radius = float(self.radius_spin.value())
        data.modea_workers = int(self.workers_spin.value())
        data.tonemap_auto = bool(self.tonemap_combo.currentData())
        data.modea_sdr_nits = int(self.sdr_spin.value())
        data.modea_hdr_method = ff.normalize_hdr_method(self.hdr_method_combo.currentData())
        data.modea_canvas = self.canvas_check.isChecked()
        size = self.canvas_combo.currentData()
        if size:
            data.modea_canvas_size = [int(size[0]), int(size[1])]
        data.modea_keep_bars = bool(self.fit_combo.currentData())
        data.modea_subfolders = self.subfolder_check.isChecked()
        data.open_when_done = self.open_when_done_check.isChecked()
        data.modea_labels = dict(self._labels)
        save_settings(data)

    def shutdown(self, wait: bool = True) -> bool:
        """外壳关闭窗口时调用：停掉后台任务并保存设置。"""
        if self._worker is not None:
            if not wait:
                self._worker.cancel()
            else:
                answer = QMessageBox.question(
                    self, "任务进行中", "分析/截图任务尚未完成，确定退出吗？",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    return False
                self._worker.cancel()
                self._worker.wait(5000)
        self._closing = True
        probe = self._probe_worker
        if probe is not None:
            try:
                probe.cancel()
                probe.wait(3000)
            except RuntimeError:
                pass
            self._probe_worker = None
        self._persist_settings()
        return True


def _parse_time(text: str) -> float | None:
    """把 95 / 1:35 / 1:02:35.5 解析成秒。"""
    text = text.strip().replace("：", ":")
    if not text:
        return None
    parts = text.split(":")
    if len(parts) > 3:
        return None
    try:
        numbers = [float(p) for p in parts if p != ""]
    except ValueError:
        return None
    if len(numbers) != len([p for p in parts if p != ""]):
        return None
    if len(numbers) == 1:
        return max(0.0, numbers[0])
    if len(numbers) == 2:
        return max(0.0, numbers[0] * 60 + numbers[1])
    return max(0.0, numbers[0] * 3600 + numbers[1] * 60 + numbers[2])
