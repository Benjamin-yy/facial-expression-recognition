# EmoNexus（灵犀）v2.1

面向 Windows 与 Android 的离线表情识别应用。新版使用作者公开的 DDAMFN++ 七类权重，附带 MobileFaceNet 极速档；不使用原 v2.0 的自训练权重，也不使用 EfficientNet-B0。

- **[下载 v2.1 安装包与模型](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v2.1)**
- [使用说明](apps/v21/USAGE.md) · [模型选型与公开权重来源](apps/v21/MODEL_SELECTION.md) · [更新记录](apps/v21/RELEASE_NOTES.md)
- 最终七类：`anger / disgust / fear / happiness / sadness / surprise / neutral`。
- 新增实时情绪时间轴、七维情绪画像、自动 HTML/PNG/JSON 报告、一键截图与新版界面。
- Windows ZIP 解压即用；Android 7.0+，独立包名，可与旧版同时安装。
- 新模型构建和测试由 GitHub Actions 完成，无需在本机训练。构建时下载固定作者权重，校验哈希及导出一致性。
- “最新论文”不等于“可直接部署的最好模型”：本次对 2025–2026 年研究与公开检查点的核查及取舍见模型选型文档。DDAMFN++ 并非 2026 年首发，不作全球最优声明。

## v2.0 完整保留

[旧版安装包](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v2.0) · [旧版代码备份分支](https://github.com/Benjamin-yy/facial-expression-recognition/tree/archive/v2.0-original)

原来的 `docs/model/`、`models/best_model.pt`、`src/` 与 `src7/` 保留，便于继续使用和研究自己的模型。网页版目前沿用 v2.0；v2.1 此次更新原生 Windows 和 Android 应用。

重建旧版时在 Actions 中选择 `archive/v2.0-original` 分支；新版使用 `Build and release EmoNexus v2.1`。不要把旧版包含 contempt、缺少 neutral 的模型直接改标签当成新版七类模型。

<details>
<summary>展开 v2.0 原始项目说明、训练方法与实验结果</summary>

# EmoNexus（灵犀 · 情感感知）

基于端侧人工智能的实时情感感知系统：7 类情绪（开心、悲伤、生气、恐惧、惊讶、厌恶、轻蔑），电脑 / 手机 / 网页本地运行。

在线体验：https://benjamin-yy.github.io/facial-expression-recognition/ （电脑或手机浏览器打开，允许摄像头即可；也可上传图片）

## 本地应用下载（比网页更快）
| 平台 | 下载 | 说明 |
|---|---|---|
| Windows 10/11（64 位） | [EmoNexus-Windows-x64.zip](https://github.com/Benjamin-yy/facial-expression-recognition/releases/download/v2.0/EmoNexus-Windows-x64.zip) | 解压后双击 `EmoNexus.exe`；支持摄像头实时识别和上传图片；有独显/核显时自动用 DirectML 加速 |
| Android 7.0+ | [EmoNexus-Android.apk](https://github.com/Benjamin-yy/facial-expression-recognition/releases/download/v2.0/EmoNexus-Android.apk) | 允许“安装未知来源应用”后安装；前/后摄像头切换，也可选择相册照片 |

全部版本见 [Releases](https://github.com/Benjamin-yy/facial-expression-recognition/releases)。识别都在本机完成，画面不上传。

- Windows 版：Python + Tkinter 界面，OpenCV YuNet 人脸检测，ONNX Runtime（DirectML，失败自动回退 CPU）推理；代码在 `apps/windows/`。
- Android 版：Kotlin + CameraX，ML Kit 人脸检测（模型内置，不依赖 Google Play 服务），ONNX Runtime Android（CPU）推理；代码在 `apps/android/`。
- 换模型：替换 `docs/model/emotion.onnx` 和 `docs/model/config.json`（或放到 `apps/model/`），然后在 Actions 里运行 “Build apps (Windows + Android)”（可填写新的版本号；模型太大不便放仓库时可填 `model_url`/`config_url`）。两端都从 `config.json` 读取输入名、输入尺寸和类别，不用改代码。Windows 版也可以直接替换解压目录里 `model/` 下的两个文件。

## 表情类别
开心 happy · 悲伤 sad · 生气 anger · 恐惧 fear · 惊讶 surprise · 厌恶 disgust · 轻蔑 contempt

## 参考的最新研究
- POSTER++（Pattern Recognition 2025）：RAF-DB 92.21%，AffectNet-7 67.49%，但 43.7M 参数、8.4 GFLOPs，不适合浏览器实时。
- DDAMFN（2023）、DAF-MHSCA（2025）、OQ-FERNet（PLoS One 2026，RAF-DB 93.12%，AffectNet-7 68.32%）等轻量化方向。
- HSEmotion（Savchenko，ABAW 2024）：在 VGGFace2 人脸识别 + 完整 AffectNet 表情上预训练的 EfficientNet，可在手机端运行。本项目采用它作为骨干。

骨干对比（7 类线性探测，同一验证子集）：HSEmotion enet_b0_8_va_mtl 75.0%，enet_b0_8_best_vgaf 73.5%，ImageNet EfficientNet-B0 46.5%。

## 数据（去重后）
AffectNet（多个 HF 镜像合并）+ RAF-DB + FER+ + ExpW，去掉 neutral，训练 45,701 / 验证 5,504 / 测试 9,440 张；测试集与训练集按图片哈希去重。

## 模型与训练
- HSEmotion EfficientNet-B0（enet_b0_8_va_mtl），输入 224×224，ImageNet 归一化
- v2.0：Kaggle 双 T4 全量微调整个网络 15 轮（AdamW + OneCycle，label smoothing 0.1，类别加权，随机裁剪/旋转/颜色抖动/随机擦除增强，EMA 权重，取验证集最好的第 13 轮）
- 推理：原图 + 水平翻转取平均（已写进 ONNX 图）
- ONNX 约 8 MB（权重 fp16 存储，fp32 计算）

## 结果（去重后的 7 类测试集，9,440 张）
| | 准确率 | 宏 F1 |
|---|---|---|
| v2.0（全量微调） | **83.3%** | **0.784** |
| v1.0（只微调后两段） | 82.5% | 0.777 |
| 旧模型（MobileNetV3-Small，同口径） | 73.3% | 0.661 |

分来源：AffectNet 77.7%，RAF-DB 90.8%，FER+ 89.4%，ExpW 50.8%。

| 类别 | Precision | Recall | F1 |
|---|---|---|---|
| happy | 0.972 | 0.948 | 0.960 |
| sad | 0.803 | 0.820 | 0.811 |
| anger | 0.745 | 0.748 | 0.747 |
| fear | 0.661 | 0.649 | 0.655 |
| surprise | 0.815 | 0.777 | 0.796 |
| disgust | 0.635 | 0.718 | 0.674 |
| contempt | 0.773 | 0.817 | 0.795 |

![confusion](results/confusion_matrix_7cls.png)

7 类训练代码在 `src7/`（旧 8 类版本在 `src/`）。

## 使用
```bash
pip install -r requirements.txt
python src/prepare_data.py          # 下载并整理数据
python src/train.py --epochs 10     # 训练（支持断点续训）
python src/evaluate.py              # 测试集评估
python src/export_onnx.py           # 导出网页用 ONNX
python src/predict.py --webcam      # 本地摄像头实时识别
python src/predict.py --image a.jpg
```

## 网站
`docs/` 为纯前端：MediaPipe 人脸检测 + onnxruntime-web 本地推理，图像不上传服务器。摄像头需 HTTPS。

</details>

