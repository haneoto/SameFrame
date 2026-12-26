@echo off
chcp 65001 >nul
cd /d "%~dp0"

rem 优先用打包好的 exe
if exist "dist\SameFrame\SameFrame.exe" (
    start "" "dist\SameFrame\SameFrame.exe"
    exit /b 0
)

rem 其次用 pythonw（不弹控制台窗口）
where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw "app.py"
    exit /b 0
)

rem 最后退回 python（会带一个控制台窗口）
python "app.py"
