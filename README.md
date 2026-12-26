# SameFrame

从同一集的多个视频版本里截取同一帧画面，导出为 PNG。Windows 桌面工具，PySide6 界面，依赖 ffmpeg。

## 功能

| 模式 | 用途 | 前提 |
| --- | --- | --- |
| A · 多版本自动对齐 | 同一集的不同版本时间轴不同、帧率不同、HDR/SDR 混排 | 各版本内容基本相同 |
| B · 按帧号截图 | 按指定帧号批量截取多个视频的同一帧 | 各视频是同一版本 |

模式 A 流程：音频包络互相关估算版本间偏移 → 基准版在随机时间点附近找镜头切点 → 各版本在预测位置 ± 查找半径内逐帧比对选最相似帧 → 导出。只在镜头切换处取帧，避开淡入淡出、静止镜头与黑场。

## 安装与运行

### 直接使用

从 [Releases](https://github.com/haneoto/SameFrame/releases) 下载 `SameFrame-vX.Y-win64.zip`，解压后运行 `SameFrame\SameFrame.exe`。

程序需要 ffmpeg 与 ffprobe，发布包不内置。任选一种方式提供：

- 将 `ffmpeg.exe`、`ffprobe.exe` 放到 `SameFrame.exe` 所在目录
- 安装 ffmpeg 并加入 `PATH`
- 设置环境变量 `VSHOT_FFMPEG`、`VSHOT_FFPROBE` 指向可执行文件

ffmpeg 查找顺序：环境变量 `VSHOT_FFMPEG` / `VSHOT_FFPROBE` → `PATH` → 程序目录（源码根目录或 exe 所在目录）。

### 从源码运行

需要 Python 3.10+ 与 ffmpeg（含 ffprobe）。

```powershell
pip install -r requirements.txt
python app.py
```

Windows 下也可双击 `启动.bat`：优先启动 `dist\SameFrame\SameFrame.exe`，否则用 `pythonw` 启动（不弹控制台）。

## 模式 A：多版本自动对齐

常用参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| 截几个点 | 3 | 导出几组时间点 |
| 随机挑点 | 开 | 关闭后使用固定种子 |
| 手动填点 | 空 | 如 `1:23.5`，多个用分号分隔；留空自动挑点 |
| 查找半径 | ±0.5 秒 | 各版本在预测位置前后搜索的范围 |
| 并发数 | 4 | 同时比对、导出的版本数；机械硬盘建议 2–3，SSD 4–6 |
| 统一输出尺寸 | 开 | 所有版本导出为同一分辨率，默认 3840×2160 |
| 补黑边 / 裁黑边 | 补黑边 | 比例不符时补黑边保留完整画面，或裁切填满画布；不做非等比拉伸 |
| HDR 色调映射 | 自动 | 仅对 HDR 素材做 HDR→SDR 映射 |
| HDR10 映射 | 元数据 (Spline) | 或固定值 (Hable)，对应 MPC VR 的转换方式 |
| SDR 亮度(尼特) | 100 | 50–300，越大成片越暗 |
| 输出路径 | 空 | 留空输出到第一个版本所在目录的「同一帧」文件夹 |
| 每个时间点建立文件夹 | 开 | 关闭则图片平铺，文件名前加 `point-NN_` 前缀 |

基准版按以下优先级自动选择：非 Dolby Vision → 非全范围 → SDR → BT.709 → 8 bit yuv420p → 帧率接近 25 fps。也可手动指定。

结果表显示切点时刻、找到的版本数、各版本帧号与相似度、结果状态。悬停可查看完整时刻、帧号与判定依据。

导出结构：

```
point-01_22691,25/
  版本名_22691,25.png
```

文件夹名用基准版的帧号与帧率，文件名用各版本自己的帧号；换算关系为「帧号 ÷ 帧率 = 秒」。50 fps 版本的帧号是 25 fps 版本的两倍。

## 模式 B：按帧号截图

- 添加视频：拖入文件/文件夹（递归扫描）、粘贴路径（分号或换行分隔）、文件对话框选择；自动过滤非视频文件。
- 帧号格式：`12333` 或 `12333,25`（帧号,截图帧率），帧率决定换算时刻。
- 统一输出尺寸：可选 3840×2160 / 2560×1440 / 1920×1080，配合「补黑边」或「裁黑边」。补黑边保留完整画面；裁黑边只检测当前截取帧的黑边并放大铺满。默认开启。
- 并发数 1–32，支持取消、进度与完成后自动打开目录。
- 右键菜单：移除、清空、打开所在文件夹、复制文件名或完整路径。
- 列表列可右键自定义显隐、拖动排序，设置会记住。

导出命名：

```
序号_帧号,截图帧率_命名标识.png
```

命名标识取该行「命名标识」→ 批量命名标识 → 视频文件名。列表超过 100 个时序号补零到 3 位。示例：`01_12333,25_版本1.png`。

## HDR 处理

支持识别 SDR、HDR10、HLG、HDR Vivid、HDR10+、Dolby Vision。

- 自动（默认）：HDR 素材做色调映射，SDR 原样导出。
- 关闭：按原始色值导出，HDR 画面会发灰。
- HDR10：按 MPC Video Renderer 的「元数据（Spline）」或「固定值（Hable）」转换，可在界面选择；「SDR 亮度(尼特)」对应 PotPlayer/MPC 的 SDR 亮度，表示假定的 SDR 白点亮度，数值越大成片越暗。
- HLG：使用 ffmpeg `zscale` 色调映射。
- Dolby Vision：用 libplacebo 应用 DV RPU 后做 BT.2390 色调映射与感知色域压缩，不进入 HDR10 路径；不受 SDR 亮度与 HDR10 映射选项影响。

## 命令行

```powershell
python -m vshot2 "D:\Videos\Show\*.mp4" -n 5 -o out --seed 7 -w 4
```

| 参数 | 说明 |
| --- | --- |
| `-n, --points` | 截几个点（默认 5） |
| `-o, --out` | 输出目录（默认 `output`） |
| `-r, --radius` | 各版本搜索半径，秒（默认 0.5） |
| `-w, --workers` | 并发数（默认 1） |
| `--seed` | 随机种子 |
| `--ref` | 指定基准版序号（从 1 开始） |
| `--no-tonemap` | HDR 素材不做色调映射 |
| `--sdr-nits N` | SDR 目标显示亮度，尼特（默认 100，50–300） |
| `--hdr-method {metadata,fixed}` | HDR10 转换方式（默认 `metadata`） |
| `--canvas 3840x2160` | 统一输出分辨率；默认不统一 |
| `--fill` | 统一尺寸时裁切填满（默认补黑边） |
| `--flat` | 不建子文件夹，图片平铺 |
| `--list` | 只列出探测到的版本信息，不截图 |

## 打包

```powershell
pip install pyinstaller
python build.py             # dist\SameFrame\SameFrame.exe（目录模式）
python build.py --onefile   # dist\SameFrame.exe（单文件）
python build.py --no-ffmpeg # 目录模式，不附带 ffmpeg/ffprobe
```

目录模式默认把 PATH 中的 `ffmpeg.exe`、`ffprobe.exe` 复制到 `dist\SameFrame\`；加 `--no-ffmpeg` 可跳过。版本号在 `vshot2/config.py` 的 `APP_VERSION` 与 `APP_VERSION_TUPLE`。

推送 `v*` 标签会触发 GitHub Actions 自动测试、构建并发布 Release；发布包不内置 ffmpeg。

## 测试

```powershell
python tests\test_vshot2.py
python -m pyflakes vshot2 tests app.py
```

## 常见问题

**截出来的图不是同一帧？**
查看「各版本帧号」列的相似度。低于 0.95 通常说明该版本与其他版本差异较大（硬字幕位置不同、有删减等），可增大查找半径重试。

**某个版本总是「未找到」？**
通常是片头差异超出音频对齐范围或该版本有删减。可手动指定基准版或增大查找半径。

**导出很慢？**
4K 单张 PNG 约 1–2 秒。可提高并发数（超过 4 收益递减），或关闭「统一输出尺寸」。

**HDR 图发灰？**
将「HDR 色调映射」设为「自动」。正常 SDR 素材不要开启映射，否则会偏色。

**双击 app.py 弹出黑窗口？**
`.py` 关联的是控制台程序，属正常现象；改用 `启动.bat` 或打包后的 exe。

## 项目结构

```
app.py                 启动入口
启动.bat               双击启动（优先 exe，其次 pythonw）
build.py               PyInstaller 打包
requirements.txt       Python 依赖
vshot2/
  config.py            常量、视频扩展名、路径收集
  framespec.py         帧号解析
  naming.py            导出命名
  ffmpeg.py            ffprobe 探测、取帧、色调映射、单帧导出
  mpc_tonemap.py       MPC VR HDR10→SDR 的 CPU 实现
  audioalign.py        音频包络互相关，估算版本间偏移
  matchcore.py         图像度量、切点打分、选帧
  pipeline.py          模式 A 编排
  worker.py            模式 A 后台线程
  batch.py             模式 B 后台线程
  main.py              样式表与启动
  main_window.py       窗口外壳
  modea_page.py        模式 A 界面
  modeb_page.py        模式 B 界面
  appconfig.py         配置持久化
  assets/              图标与样式资源
tests/
  test_vshot2.py       单元测试
```
