# EmoNexus（灵犀）v2.2 —— 基于端侧人工智能的实时情感感知系统

Windows / Android / 网页三端，本机离线识别 7 种表情 + “平静”状态，画面不上传。

| 平台 | 下载 |
|---|---|
| Windows 10/11 64 位 | [EmoNexus-Windows-x64.zip](https://github.com/Benjamin-yy/facial-expression-recognition/releases/download/v2.2/EmoNexus-Windows-x64.zip) |
| Android 7.0+（可覆盖升级 v2.1） | [EmoNexus-Android.apk](https://github.com/Benjamin-yy/facial-expression-recognition/releases/download/v2.2/EmoNexus-Android.apk) |
| 网页 | https://benjamin-yy.github.io/facial-expression-recognition/ |

[v2.2 Release](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v2.2) · [使用说明](apps/v22/USAGE.md) · [更新记录](apps/v22/RELEASE_NOTES.md) · [模型评估](results/v22_eval.md) · 旧版：[v2.1](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v2.1) / [v2.0](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v2.0) / [v1.0](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v1.0)

## v2.2 更新
- **界面**：识别结果不再遮挡摄像头（画面上只有细人脸框和小标签，结果条在画面下方），摄像头画面尽可能大；深色模式；统一靛蓝/长春花配色。
- **稳定显示**：概率 EMA（α=0.3）+ 5 帧投票 + 连续 3 帧才切换标签；最高概率 < 45% 显示“识别中…”，表情较弱显示“平静”；“有点开心 / 开心 / 很开心”式友好标签；统计每分钟标签切换次数。
- **预处理**：按双眼关键点摆正人脸，1.25 倍方形裁剪，三端一致；MobileFaceNet 的 [-1,1] 归一化写在 ONNX 图里，各端统一用 ImageNet 均值方差。
- **新功能**：实时时间轴、八维画像 + 中文小结、HTML/PNG/JSON 报告、带水印一键截图（Android 相册 Pictures/EmoNexus，Windows 图片\EmoNexus）、多人识别（最多 3 人）、历史记录、设置（帧率、平滑程度、加速方式、摄像头、外观）。
- **加速**：Android XNNPACK（可选 NNAPI，失败回退 CPU）；Windows DirectML（失败回退 CPU）；fp16 存储，不做 int8 量化。

## 模型（不训练，使用现成模型）
- **精度**：v2.0 EfficientNet-B0（HSEmotion 骨干 + 本项目 v2.0 微调，图内翻转 TTA）× 0.7 + [EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib) MobileFaceNet `mbf_va_mtl` × 0.3；“平静”概率来自 MobileFaceNet。12.3 MB，本机 2 核 CPU 49 ms/帧（仅表情模型）。
- **极速**：MobileFaceNet 单模型，4.2 MB，13 ms/帧。
- 构建脚本 [apps/v22/build_model.py](apps/v22/build_model.py)：下载固定 commit 的上游 ONNX、校验哈希、在图内融合；输出 `docs/model/v22/`。

### 同一测试子集上的对比（1,999 张，v2.0 去重 7 类测试集分层抽样）
| 模型 | ONNX MB | 7类准确率 | 宏F1 | 6类准确率(不含轻蔑) | AffectNet | RAF-DB | FER+ | ExpW | 平静召回(400张) | 情绪图被判平静 |
|---|---|---|---|---|---|---|---|---|---|---|
| b0ft_v20 | 8.1 | 82.94% | 0.7804 | 83.50% | 77.9% | 90.5% | 91.3% | 50.0% | — | 0.0% |
| enet_b0_8_va_mtl | 16.0 | 71.54% | 0.6572 | 73.39% | 71.5% | 76.1% | 70.8% | 44.6% | 49.5% | 5.2% |
| enet_b0_8_va_mtl +flip | 16.0 | 70.64% | 0.6484 | 72.49% | 69.7% | 75.3% | 70.8% | 48.6% | 51.5% | 5.5% |
| enet_b0_8_best_vgaf | 16.0 | 69.38% | 0.6462 | 71.53% | 70.8% | 74.2% | 64.5% | 45.9% | 48.5% | 6.6% |
| enet_b0_8_best_vgaf +flip | 16.0 | 70.39% | 0.6571 | 72.17% | 72.3% | 73.4% | 66.6% | 45.9% | 48.5% | 6.5% |
| enet_b0_8_best_afew | 16.0 | 69.03% | 0.6222 | 72.11% | 67.7% | 73.6% | 70.6% | 45.9% | 47.8% | 5.8% |
| enet_b0_8_best_afew +flip | 16.0 | 69.63% | 0.6318 | 72.38% | 68.1% | 74.4% | 71.1% | 48.6% | 48.8% | 6.0% |
| enet_b2_8 | 30.8 | 69.73% | 0.6510 | 72.65% | 72.1% | 73.2% | 64.5% | 44.6% | 48.5% | 4.6% |
| enet_b2_8 +flip | 30.8 | 69.48% | 0.6447 | 72.06% | 70.5% | 73.6% | 66.4% | 45.9% | 50.2% | 5.2% |
| enet_b2_7 | 30.8 | 70.39% | 0.5794 | 74.88% | 66.1% | 79.8% | 72.9% | 47.3% | 60.0% | 8.3% |
| enet_b2_7 +flip | 30.8 | 69.58% | 0.5679 | 74.03% | 64.5% | 79.4% | 73.6% | 45.9% | 60.2% | 8.4% |
| mobilevit_va_mtl | 39.4 | 68.73% | 0.6445 | 72.33% | 72.9% | 67.0% | 66.4% | 39.2% | 42.5% | 3.0% |
| mobilevit_va_mtl +flip | 39.4 | 68.88% | 0.6446 | 72.43% | 72.1% | 69.5% | 65.4% | 41.9% | 44.0% | 3.4% |
| mbf_va_mtl | 8.3 | 70.94% | 0.6592 | 73.12% | 72.2% | 74.2% | 69.4% | 40.5% | 58.0% | 7.0% |
| mbf_va_mtl +flip | 8.3 | 70.84% | 0.6579 | 73.02% | 72.6% | 72.8% | 69.4% | 41.9% | 57.8% | 7.2% |
| ddamfnpp_v21 | 16.8 | 69.18% | 0.5662 | 73.60% | 64.6% | 80.8% | 70.8% | 40.5% | 53.2% | 6.8% |
| ddamfnpp_v21 +flip | 16.8 | 68.98% | 0.5632 | 73.39% | 64.5% | 80.8% | 70.4% | 39.2% | 54.8% | 6.8% |
| **v2.2 精度：B0(v2.0)×0.7 + MobileFaceNet×0.3** | 12.3 | 83.09% | 0.7857 | 83.45% | 78.8% | 90.1% | 89.9% | 52.7% | 55.8% | 5.5% |

融合模型 7 类混淆矩阵：

| 真实\预测 | 开心 | 悲伤 | 生气 | 恐惧 | 惊讶 | 厌恶 | 轻蔑 |
|---|---|---|---|---|---|---|---|
| 开心 | 636 | 1 | 6 | 3 | 11 | 8 | 1 |
| 悲伤 | 4 | 269 | 14 | 15 | 11 | 10 | 7 |
| 生气 | 2 | 10 | 187 | 7 | 9 | 18 | 9 |
| 恐惧 | 1 | 12 | 10 | 112 | 26 | 9 | 0 |
| 惊讶 | 8 | 4 | 14 | 38 | 245 | 7 | 3 |
| 厌恶 | 5 | 10 | 16 | 3 | 3 | 110 | 5 |
| 轻蔑 | 1 | 4 | 3 | 0 | 4 | 6 | 102 |

- 结论很直接：**没有任何现成开源模型单独超过 v2.0 的模型**（它们没见过本测试集的数据来源，零样本 69–72%）。各种融合只提高 0.1–0.4 点，达不到“明显更好”的 +0.7 点门槛；采用 B0 + MobileFaceNet 融合是因为它**新增“平静”且 7 类准确率、F1 不降**、体积小、速度快。
- 内部测试集与 v2.0 训练数据同源，对 v2.0 模型偏乐观。v2.0 在完整 9,440 张测试集上为 83.26% / 0.7841。
- 平静：融合模型在 400 张 neutral 测试图上召回 55.8%，情绪图片被判平静 5.5%；合并 8 类准确率 76.0%。
- 应用实际管线（YuNet 检测 → 摆正裁剪 → 模型）在 300 张测试图上 80.0%，与直接缩放 80.0% 一致，预处理和类别映射正确。

### 公开基准与许可
| 模型 | 公开成绩 | 取舍 |
|---|---|---|
| EmotiEffLib / HSEmotion | AffectNet-8 61–63%，AffectNet-7 64.6–66.5%（[作者 README](https://github.com/sb-ai-lab/EmotiEffLib)） | Apache-2.0，ONNX 可直接用，采用 MobileFaceNet |
| DDAMFN++（v2.1） | AffectNet-7 67.1%（[作者仓库](https://github.com/SainingZhang/DDAMFN)） | 无“轻蔑”，本测试集 69.2% |
| POSTER++ / QCS（2025） | RAF-DB 92.2% / 92.5%，AffectNet-7 67.5% / 67.9%（[对比来源](https://nhsjs.com/2026/reading-older-faces-accuracy-of-open-source-facial-expression-recognition)） | IR-50 等大骨干，不适合手机实时 |
| OQ-FERNet（PLOS ONE 2026） | RAF-DB 93.12%，AffectNet-7 68.32%（[论文](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0359554)） | 未发布训练好的权重 |
| HF ViT（trpakov、mo-thecreator） | 模型卡自报 | 343 MB，超出端侧体积上限 |

模型许可：EmotiEffLib 代码与模型 Apache-2.0；HSEmotion 骨干 Apache-2.0；v2.0 微调权重为本项目所有，训练数据（AffectNet、RAF-DB、FER+、ExpW）遵循各自研究许可。

识别结果只是表情识别模型的统计，不代表真实情绪、心理状态或性格。

<details>
<summary>v2.1 说明（DDAMFN++ 版本）</summary>


面向 Windows 与 Android 的离线表情识别应用。新版使用作者公开的 DDAMFN++ 七类权重，附带 MobileFaceNet 极速档；不使用原 v2.0 的自训练权重，也不使用 EfficientNet-B0。

- **[下载 v2.1 安装包与模型](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v2.1)**
- [使用说明](apps/v21/USAGE.md) · [模型选型与公开权重来源](apps/v21/MODEL_SELECTION.md) · [更新记录](apps/v21/RELEASE_NOTES.md)
- 最终七类：`anger / disgust / fear / happiness / sadness / surprise / neutral`。
- 新增实时情绪时间轴、七维情绪画像、自动 HTML/PNG/JSON 报告、一键截图与新版界面。
- Windows ZIP 解压即用；Android 7.0+，独立包名，可与旧版同时安装。
- 新模型构建和测试由 GitHub Actions 完成，无需在本机训练。构建时下载固定作者权重，校验哈希及导出一致性。
- “最新论文”不等于“可直接部署的最好模型”：本次对 2025–2026 年研究与公开检查点的核查及取舍见模型选型文档。DDAMFN++ 并非 2026 年首发，不作全球最优声明。


</details>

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

