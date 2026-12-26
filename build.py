"""用 PyInstaller 打包成 exe。

    python build.py              # 目录模式（启动快）
    python build.py --onefile    # 单文件模式
    python build.py --no-ffmpeg  # 不附带 ffmpeg.exe / ffprobe.exe

打包完成后：dist\\SameFrame\\SameFrame.exe 或 dist\\SameFrame.exe
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "SameFrame"
ENTRY = ROOT / "app.py"
ICON = ROOT / "vshot2" / "assets" / "app.png"
VERSION_FILE = ROOT / "build" / "version_info.txt"

sys.path.insert(0, str(ROOT))

from vshot2.config import APP_NAME_CN, APP_VERSION, APP_VERSION_TUPLE  # noqa: E402


def write_version_file() -> Path:
    """生成 Windows 文件属性里的版本信息，让 exe 显示「版本 1.0」。"""
    VERSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    quad = "".join(f"{part}, " for part in APP_VERSION_TUPLE).rstrip(", ")
    text = f"""VSVersionInfo(
  ffi=FixedFileInfo(
    filevers=({quad}),
    prodvers=({quad}),
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo([
      StringTable('080404B0', [
        StringStruct('CompanyName', 'SameFrame'),
        StringStruct('FileDescription', '{APP_NAME_CN}'),
        StringStruct('FileVersion', '{APP_VERSION}'),
        StringStruct('InternalName', '{NAME}'),
        StringStruct('LegalCopyright', 'SameFrame'),
        StringStruct('OriginalFilename', '{NAME}.exe'),
        StringStruct('ProductName', '{NAME}'),
        StringStruct('ProductVersion', '{APP_VERSION}')
      ])
    ]),
    VarFileInfo([VarStruct('Translation', [2052, 1200])])
  ]
)
"""
    VERSION_FILE.write_text(text, encoding="utf-8")
    return VERSION_FILE


def main() -> int:
    onefile = "--onefile" in sys.argv
    bundle_ffmpeg = "--no-ffmpeg" not in sys.argv
    if not ICON.is_file():
        print(f"警告：找不到图标 {ICON}，将使用默认图标")

    version_file = write_version_file()
    print(f"版本：{APP_VERSION}  （{version_file}）")

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean",
        "--windowed",
        "--name", NAME,
        "--version-file", str(version_file),
        "--add-data",
        f"{ROOT / 'vshot2' / 'assets'}{';' if sys.platform == 'win32' else ':'}vshot2/assets",
        "--hidden-import", "PySide6.QtCore",
        "--hidden-import", "PySide6.QtGui",
        "--hidden-import", "PySide6.QtWidgets",
        "--hidden-import", "numpy",
        "--collect-submodules", "numpy",
    ]
    if ICON.is_file():
        cmd += ["--icon", str(ICON)]
    if onefile:
        cmd.append("--onefile")
    cmd.append(str(ENTRY))

    print("执行：", " ".join(cmd))
    code = subprocess.call(cmd, cwd=str(ROOT))
    if code != 0:
        return code

    target = ROOT / "dist" / NAME
    if target.is_dir() and bundle_ffmpeg:
        # 目录模式：把 ffmpeg 一起带上，方便拷到没装 ffmpeg 的机器
        for tool in ("ffmpeg.exe", "ffprobe.exe"):
            found = shutil.which(tool)
            if found:
                shutil.copy2(found, target / tool)
                print(f"已附带 {tool}")

    print("\n打包完成：")
    print(f"  {target if target.is_dir() else target.with_suffix('.exe')}")
    print(f"  版本 {APP_VERSION}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
