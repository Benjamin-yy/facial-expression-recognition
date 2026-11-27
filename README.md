# 实时面部表情识别（7 类）

在线体验：https://benjamin-yy.github.io/facial-expression-recognition/ （电脑或手机浏览器打开，允许摄像头即可；也可上传图片）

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
- 冻结前部，微调最后 2 个 stage + 新 7 类头；AdamW，label smoothing 0.1，类别加权，特征遮挡增强
- 推理：原图 + 水平翻转取平均（已写进 ONNX 图）
- ONNX 约 8 MB（权重 fp16 存储，fp32 计算）

## 结果（去重后的 7 类测试集，9,440 张）
| | 准确率 | 宏 F1 |
|---|---|---|
| 新模型 | **82.5%** | **0.777** |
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
