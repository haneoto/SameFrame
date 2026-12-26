"""程序入口。"""

from __future__ import annotations

import ctypes
import os
import sys


def _set_app_user_model_id() -> None:
    if os.name != "nt":
        return
    try:
        from .config import APP_ID
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass


STYLE_SHEET = """
QWidget {
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 14px;
    color: #1f2430;
}
QMainWindow, QDialog { background: #f6f7f9; }
QMenuBar { background: #f6f7f9; padding: 2px 4px; }
QMenuBar::item { padding: 4px 10px; border-radius: 4px; }
QMenuBar::item:selected { background: #e4e8ef; }
QMenu { background: #ffffff; border: 1px solid #d9dee6; padding: 4px; }
QMenu::item { padding: 6px 22px; border-radius: 4px; }
QMenu::item:selected { background: #eaf1fb; }

QGroupBox {
    background: #ffffff;
    border: 1px solid #e2e6ec;
    border-radius: 10px;
    margin-top: 12px;
    padding: 9px 12px 9px 12px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    top: 2px;
    padding: 0 6px;
    color: #5a6472;
    font-size: 13px;
    font-weight: 600;
}

QLabel { background: transparent; }
QLabel#count { color: #6b7480; font-size: 13px; }
QLabel#status { color: #6b7480; font-size: 13px; }
QLabel#preview {
    color: #1668d2;
    font-family: "Cascadia Mono", Consolas, monospace;
    font-size: 14.5px;
    background: #f3f7fd;
    border: 1px solid #dfe8f5;
    border-radius: 6px;
    padding: 2px 10px;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {
    border: 1px solid #d9dee6;
    border-radius: 6px;
    padding: 3px 8px;
    background: #ffffff;
    selection-background-color: #1a73e8;
    selection-color: #ffffff;
}
QSpinBox, QDoubleSpinBox { padding-right: 24px; }
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {
    border-color: #bcc6d4;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus {
    border-color: #1a73e8;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
QComboBox:disabled, QPlainTextEdit:disabled {
    background: #f4f6f8;
    color: #a4acb7;
    border-color: #e6e9ee;
}
QComboBox { padding-right: 26px; }
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 24px;
    border: none;
    background: transparent;
}
QComboBox::down-arrow {
    width: 10px;
    height: 6px;
    image: url("@ASSETS@/combo_arrow.svg");
}
QComboBox::down-arrow:disabled {
    image: url("@ASSETS@/combo_arrow_disabled.svg");
}
QComboBox QAbstractItemView {
    border: 1px solid #d9dee6;
    border-radius: 6px;
    padding: 4px;
    background: #ffffff;
    selection-background-color: #eaf1fb;
    selection-color: #1f2430;
    outline: none;
}
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 18px;
    margin: 2px 2px 0 0;
    border: none;
    border-top-right-radius: 5px;
    background: transparent;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 18px;
    margin: 0 2px 2px 0;
    border: none;
    border-bottom-right-radius: 5px;
    background: transparent;
}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background: #eef2f8;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    width: 9px;
    height: 6px;
    image: url("@ASSETS@/spin_up.svg");
}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    width: 9px;
    height: 6px;
    image: url("@ASSETS@/spin_down.svg");
}
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {
    image: url("@ASSETS@/spin_up_disabled.svg");
}
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {
    image: url("@ASSETS@/spin_down_disabled.svg");
}

QPushButton {
    padding: 4px 16px;
    border: 1px solid #d9dee6;
    border-radius: 6px;
    background: #ffffff;
    color: #2b323d;
}
QPushButton:hover { background: #f2f6fc; border-color: #b9c6d8; }
QPushButton:pressed { background: #e7eefa; }
QPushButton:disabled { color: #adb5c0; background: #f4f6f8; border-color: #e6e9ee; }
QPushButton#primary {
    background: #1a73e8;
    border-color: #1a73e8;
    color: #ffffff;
    font-weight: 600;
    padding: 5px 22px;
}
QPushButton#primary:hover { background: #1668d2; border-color: #1668d2; }
QPushButton#primary:pressed { background: #125bbd; }
QPushButton#primary:disabled {
    background: #b9d1f2; border-color: #b9d1f2; color: #f2f7fd;
}

QPushButton#cornerButton {
    padding: 0;
    border: 1px solid #d9dee6;
    border-radius: 9px;
    background: #ffffff;
}
QPushButton#cornerButton:hover { background: #f2f6fc; border-color: #b9c6d8; }
QPushButton#cornerButton:pressed { background: #e7eefa; }
QPushButton#cornerButton:checked {
    background: #1a73e8;
    border-color: #1a73e8;
}
QPushButton#cornerButton:checked:hover {
    background: #1668d2;
    border-color: #1668d2;
}

QCheckBox { spacing: 7px; background: transparent; }
QCheckBox::indicator {
    width: 15px; height: 15px;
    border: 1px solid #c3ccd8;
    border-radius: 4px;
    background: #ffffff;
}
QCheckBox::indicator:hover { border-color: #1a73e8; }
QCheckBox::indicator:checked {
    background: #1a73e8;
    border-color: #1a73e8;
    image: none;
}

QTabWidget::pane { border: none; background: #f6f7f9; }
QTabBar::tab {
    background: transparent;
    color: #6b7480;
    padding: 8px 16px;
    margin-right: 2px;
    border: none;
    border-bottom: 2px solid transparent;
}
QTabBar::tab:hover { color: #2b323d; }
QTabBar::tab:selected {
    color: #1a73e8;
    border-bottom: 2px solid #1a73e8;
    font-weight: 600;
}

QTableWidget {
    border: 1px solid #e2e6ec;
    border-radius: 8px;
    background: #ffffff;
    alternate-background-color: #fafbfc;
    gridline-color: #eef1f5;
    selection-background-color: #e8f1fd;
    selection-color: #1f2430;
    outline: none;
}
QTableWidget::item {
    padding: 2px 6px;
    border-right: 1px solid #eef1f5;
    border-bottom: 1px solid #f4f6f9;
}
QTableWidget::item:selected { background: #e8f1fd; color: #1f2430; }
QHeaderView::section {
    background: #fafbfc;
    border: none;
    border-right: 1px solid #dfe4ea;
    border-bottom: 1px solid #e6e9ee;
    padding: 4px 6px;
    color: #6b7480;
    font-size: 13px;
    font-weight: 600;
}
QHeaderView::section:hover { background: #f0f3f7; }
QHeaderView::section:pressed { background: #e6ebf2; }
QTableCornerButton::section { background: #fafbfc; border: none; }

QProgressBar {
    border: none;
    border-radius: 4px;
    background: #eceff3;
    height: 8px;
    text-align: center;
    color: transparent;
}
QProgressBar::chunk { background: #1a73e8; border-radius: 4px; }

QPlainTextEdit {
    font-family: "Cascadia Mono", Consolas, monospace;
    font-size: 14.5px;
    background: #fafbfc;
    border: 1px solid #e6e9ee;
    color: #4a5560;
}

QSplitter::handle { background: transparent; height: 8px; }
QScrollBar:vertical {
    background: transparent; width: 10px; margin: 2px;
}
QScrollBar::handle:vertical {
    background: #cfd6e0; border-radius: 5px; min-height: 30px;
}
QScrollBar::handle:vertical:hover { background: #b6c0cf; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal {
    background: transparent; height: 10px; margin: 2px;
}
QScrollBar::handle:horizontal {
    background: #cfd6e0; border-radius: 5px; min-width: 30px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QStatusBar { background: #f6f7f9; color: #6b7480; }
QToolTip {
    background: #2b323d;
    color: #f2f4f7;
    border: none;
    border-radius: 4px;
    padding: 6px 9px;
    font-size: 15px;
}
"""

DARK_STYLE_OVERRIDES = """
QWidget { color: #e6eaf0; }
QMainWindow, QDialog { background: #14171d; }
QMenuBar { background: #14171d; }
QMenuBar::item:selected { background: #2a3340; }
QMenu { background: #1c2129; border: 1px solid #343c4a; }
QMenu::item:selected { background: #263f63; }

QGroupBox {
    background: #1c2129;
    border: 1px solid #2a313d;
}
QGroupBox::title { color: #9aa5b5; }

QLabel#count, QLabel#status { color: #9aa5b5; }
QLabel#preview {
    color: #7fb2ff;
    background: #1b2a3f;
    border: 1px solid #2b4262;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {
    border: 1px solid #343c4a;
    background: #222833;
    selection-background-color: #4c8df6;
    selection-color: #ffffff;
}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {
    border-color: #4a5565;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus {
    border-color: #4c8df6;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
QComboBox:disabled, QPlainTextEdit:disabled {
    background: #191e26;
    color: #5f6a7a;
    border-color: #2a313d;
}
QComboBox::down-arrow { image: url("@ASSETS@/combo_arrow_dark.svg"); }
QComboBox::down-arrow:disabled { image: url("@ASSETS@/combo_arrow_disabled_dark.svg"); }
QComboBox QAbstractItemView {
    border: 1px solid #343c4a;
    background: #1c2129;
    selection-background-color: #263f63;
    selection-color: #e6eaf0;
}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background: #2f3948;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url("@ASSETS@/spin_up_dark.svg"); }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url("@ASSETS@/spin_down_dark.svg"); }
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {
    image: url("@ASSETS@/spin_up_disabled_dark.svg");
}
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {
    image: url("@ASSETS@/spin_down_disabled_dark.svg");
}

QPushButton {
    border: 1px solid #343c4a;
    background: #222833;
    color: #e6eaf0;
}
QPushButton:hover { background: #2a3340; border-color: #4a5565; }
QPushButton:pressed { background: #323d4d; }
QPushButton:disabled {
    color: #5f6a7a;
    background: #191e26;
    border-color: #2a313d;
}
QPushButton#primary {
    background: #4c8df6;
    border-color: #4c8df6;
    color: #ffffff;
}
QPushButton#primary:hover { background: #6aa0f8; border-color: #6aa0f8; }
QPushButton#primary:pressed { background: #3b7de0; border-color: #3b7de0; }
QPushButton#primary:disabled {
    background: #2d4468;
    border-color: #2d4468;
    color: #8296b3;
}
QPushButton#cornerButton {
    border: 1px solid #343c4a;
    background: #222833;
}
QPushButton#cornerButton:hover { background: #2a3340; border-color: #4a5565; }
QPushButton#cornerButton:pressed { background: #323d4d; }
QPushButton#cornerButton:checked {
    background: #4c8df6;
    border-color: #4c8df6;
}
QPushButton#cornerButton:checked:hover {
    background: #6aa0f8;
    border-color: #6aa0f8;
}

QCheckBox::indicator {
    border: 1px solid #4a5565;
    background: #222833;
}
QCheckBox::indicator:hover { border-color: #4c8df6; }
QCheckBox::indicator:checked {
    background: #4c8df6;
    border-color: #4c8df6;
}

QTabWidget::pane { background: #14171d; }
QTabBar::tab { color: #9aa5b5; }
QTabBar::tab:hover { color: #f0f3f8; }
QTabBar::tab:selected {
    color: #4c8df6;
    border-bottom: 2px solid #4c8df6;
}

QTableWidget {
    border: 1px solid #2a313d;
    background: #1c2129;
    alternate-background-color: #20262f;
    gridline-color: #2a313d;
    selection-background-color: #263f63;
    selection-color: #eaf1fb;
}
QTableWidget::item {
    border-right: 1px solid #2a313d;
    border-bottom: 1px solid #252c36;
}
QTableWidget::item:selected { background: #263f63; color: #eaf1fb; }
QHeaderView::section {
    background: #20262f;
    border-right: 1px solid #343c4a;
    border-bottom: 1px solid #2a313d;
    color: #9aa5b5;
}
QHeaderView::section:hover { background: #2a3340; }
QHeaderView::section:pressed { background: #323d4d; }
QTableCornerButton::section { background: #20262f; }

QProgressBar { background: #2a313d; }
QProgressBar::chunk { background: #4c8df6; }

QPlainTextEdit {
    background: #20262f;
    border: 1px solid #2a313d;
    color: #c5cedb;
}

QScrollBar::handle:vertical { background: #46505f; }
QScrollBar::handle:vertical:hover { background: #5b6678; }
QScrollBar::handle:horizontal { background: #46505f; }
QStatusBar { background: #14171d; color: #9aa5b5; }
QToolTip {
    background: #2c3441;
    color: #f2f4f7;
}
"""


def asset_path(name: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", name)


def build_style_sheet(dark: bool = False) -> str:
    css = STYLE_SHEET.replace("@ASSETS@", _assets_url())
    if dark:
        css += DARK_STYLE_OVERRIDES.replace("@ASSETS@", _assets_url())
    return css


def _assets_url() -> str:
    """样式表里图片用绝对路径，避免受工作目录影响。"""
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
    return folder.replace("\\", "/")


def _install_translator(app) -> None:
    """加载 Qt 自带的中文翻译，让输入框的右键菜单等原生控件显示中文。"""
    from PySide6.QtCore import QLibraryInfo, QTranslator

    folder = QLibraryInfo.path(QLibraryInfo.TranslationsPath)
    translator = QTranslator(app)
    if translator.load("qtbase_zh_CN", folder):
        app.installTranslator(translator)
        app._dsh_translator = translator  # 防止被回收


def apply_theme(app, dark: bool = False) -> None:
    """统一外观：Fusion 风格 + 浅色/深色主题 + 窗口图标。"""
    from PySide6.QtGui import QIcon

    from .config import APP_NAME, ORG_NAME

    if not getattr(app, "_dsh_translator", None):
        _install_translator(app)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    # 不设置 applicationDisplayName：Windows 会把它拼在窗口标题后面，
    # 变成「SameFrame · 40 个视频 - SameFrame」这种重复。
    app.setApplicationDisplayName("")
    app.setStyle("Fusion")
    app.setStyleSheet(build_style_sheet(dark))

    icon_path = asset_path("app.png")
    if os.path.isfile(icon_path):
        app.setWindowIcon(QIcon(icon_path))


def main() -> int:
    # 不手动调 SetProcessDpiAwareness：Qt 6 自己会设成 PER_MONITOR_AWARE_V2，
    # 我们再设一遍会被拒（"拒绝访问"）并在控制台打一堆警告。
    _set_app_user_model_id()

    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    app = QApplication(sys.argv)
    apply_theme(app)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
