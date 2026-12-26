"""主窗口外壳：一个选项卡装两种模式。

模式A：多版本同集视频，自动截到「同一帧」（镜头切换处的第一帧）。
模式B：原有功能，按帧号批量截取多个视频的同一帧。

两页各自的界面和逻辑分别在 modea_page.py 与 modeb_page.py 里；
这里只负责选项卡、窗口标题、窗口几何的保存恢复，以及退出时依次收尾。
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QTabWidget,
    QWidget,
)

from .appconfig import Settings, load_settings, save_settings
from .config import APP_NAME, APP_VERSION
from .main import apply_theme, asset_path
from .modea_page import ModeAPage
from .modeb_page import ModeBPage

TAB_MODE_A = 0
TAB_MODE_B = 1


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.settings: Settings = load_settings()
        self._pages: list = []
        self._closing = False

        app = QApplication.instance()
        if app is not None:
            apply_theme(app, dark=bool(self.settings.dark_theme))

        self._tabs = QTabWidget(self)
        self._tabs.setDocumentMode(True)
        self._tabs.setTabPosition(QTabWidget.North)
        self._tabs.setMovable(False)
        self._tabs.setUsesScrollButtons(False)
        # 关掉选项卡栏自带的基线。它会在右上角 corner 区域单独画一小段，
        # 高度和左侧接不上，看起来像「窗口置顶」掉进了另一个格子。
        self._tabs.tabBar().setDrawBase(False)
        self.setCentralWidget(self._tabs)

        self.modea_page = ModeAPage(self.settings, self._tabs)
        self.modeb_page = ModeBPage(self.settings, self._tabs)
        self._tabs.addTab(self.modea_page, "模式A · 自动找同一帧")
        self._tabs.addTab(self.modeb_page, "模式B · 按帧号截图")
        self._tabs.setTabToolTip(
            TAB_MODE_A,
            "多个版本自动对齐，在每个镜头切换点各截一张同一帧")
        self._tabs.setTabToolTip(
            TAB_MODE_B,
            "按帧号在多个视频里各截一帧")
        self._tabs.currentChanged.connect(self._on_tab_changed)

        # 右上角：主题切换 + 窗口置顶，两种模式共用。
        self.theme_btn = QPushButton(self)
        self.on_top_btn = QPushButton(self)
        for btn in (self.theme_btn, self.on_top_btn):
            btn.setObjectName("cornerButton")
            btn.setFixedSize(30, 30)
            btn.setIconSize(QSize(16, 16))
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFocusPolicy(Qt.NoFocus)
        self.on_top_btn.setCheckable(True)
        self.on_top_btn.setChecked(bool(self.settings.always_on_top))
        self.on_top_btn.toggled.connect(self._on_top_toggled)
        self.theme_btn.clicked.connect(self._on_theme_toggled)
        self._corner = QWidget(self._tabs)
        corner_layout = QHBoxLayout(self._corner)
        corner_layout.setContentsMargins(0, 0, 14, 2)
        corner_layout.setSpacing(8)
        corner_layout.addWidget(self.theme_btn)
        corner_layout.addWidget(self.on_top_btn)
        self._tabs.setCornerWidget(self._corner, Qt.TopRightCorner)
        self._update_corner_icons()

        self._pages = [self.modea_page, self.modeb_page]

        self._build_actions()
        self._restore_state()
        self._apply_title()
        if self.on_top_btn.isChecked():
            # 启动时只在置顶的情况下改标志，避免提前 show() 抢在 resize 之前
            self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.resize(1180, 760)

    # ------------------------------------------------------------- 外壳
    def _build_actions(self) -> None:
        quit_action = QAction("退出", self)
        quit_action.setShortcut(QKeySequence.Quit)
        quit_action.setShortcutContext(Qt.WindowShortcut)
        quit_action.triggered.connect(self.close)
        self.addAction(quit_action)

    def _restore_state(self) -> None:
        layout = self.settings.geometry
        if layout is not None and not layout.isEmpty():
            self.restoreGeometry(layout)
        index = TAB_MODE_B if self.settings.active_tab == TAB_MODE_B else TAB_MODE_A
        if 0 <= index < self._tabs.count():
            self._tabs.setCurrentIndex(index)

    def _on_tab_changed(self, index: int) -> None:
        self.settings.active_tab = index
        self._apply_title()

    # ------------------------------------------------------------- 主题与置顶
    def _update_corner_icons(self) -> None:
        dark = bool(self.settings.dark_theme)
        # 图标表示当前主题：浅色显示太阳，深色显示月亮；点击切换。
        icon_name = "icon_moon.svg" if dark else "icon_sun.svg"
        self.theme_btn.setIcon(QIcon(asset_path(icon_name)))
        self.theme_btn.setToolTip(
            "切换到浅色主题" if dark else "切换到深色主题")
        pinned = self.on_top_btn.isChecked()
        self.on_top_btn.setIcon(QIcon(asset_path(
            "icon_pin_active.svg" if pinned else "icon_pin.svg")))
        self.on_top_btn.setToolTip("取消窗口置顶" if pinned else "窗口置顶")

    def _on_theme_toggled(self) -> None:
        self.settings.dark_theme = not self.settings.dark_theme
        app = QApplication.instance()
        if app is not None:
            apply_theme(app, dark=bool(self.settings.dark_theme))
        self._update_corner_icons()
        save_settings(self.settings)

    def _on_top_toggled(self, on: bool) -> None:
        self.settings.always_on_top = bool(on)
        self._update_corner_icons()
        self._apply_on_top(on)

    def _apply_on_top(self, on: bool) -> None:
        """切换 WindowStaysOnTopHint。

        Windows 上改窗口标志会让窗口隐藏，所以改完要再 show() 一次，
        并保持最大化/普通状态不变。
        """
        was_max = self.isMaximized()
        self.setWindowFlag(Qt.WindowStaysOnTopHint, bool(on))
        self.show()
        if was_max:
            self.showMaximized()

    def _apply_title(self) -> None:
        self.setWindowTitle(f"{APP_NAME}  v{APP_VERSION}")

    def _persist(self) -> None:
        self.settings.active_tab = self._tabs.currentIndex()
        self.settings.geometry = self.saveGeometry()
        save_settings(self.settings)

    # ------------------------------------------------------------- 退出
    def closeEvent(self, event) -> None:  # noqa: N802
        if self._closing:
            event.accept()
            return
        # 任何一页有任务在跑就由那一页弹确认框；用户拒绝则整体不退出。
        for page in self._pages:
            if not page.shutdown(wait=True):
                event.ignore()
                return
        self._closing = True
        self._persist()
        event.accept()
