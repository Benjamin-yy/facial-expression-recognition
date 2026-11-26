# 实时面部表情识别（8 类）

在线体验：https://benjamin-yy.github.io/facial-expression-recognition/ （电脑或手机浏览器打开，允许摄像头即可；也可上传图片）

## 表情类别
生气 anger · 轻蔑 contempt · 厌恶 disgust · 恐惧 fear · 开心 happy · 平静 neutral · 悲伤 sad · 惊讶 surprise

## 数据集（合计 79,862 张）
| 来源 | 说明 | 训练 / 验证 / 测试 |
|---|---|---|
| AffectNet（子集，HF: Mauregato/affectnet_short） | 8 类，含 contempt | 20911 / 2322 / 5809 |
| RAF-DB（HF: elipaluma/RAF-DB_Kaggle） | 7 类 | 11044 / 1227 / 3068 |
| FER+（HF: deanngkl/ferplus-7cls） | FER2013 众包重标注，7 类 | 28385 / 3547 / 3549 |

数据未包含在仓库中（约 2.1 GB），运行 `python src/prepare_data.py` 自动下载。AffectNet、RAF-DB 通常仅限学术/非商业使用，请遵守各自许可。

## 模型与训练
- MobileNetV3-Small（ImageNet 预训练），输入 96×96 RGB，约 6 MB（ONNX）
- AdamW + OneCycleLR，10 轮，类别加权交叉熵 + label smoothing，较强数据增强，翻转 TTA

## 结果（测试集 12,426 张）
- 准确率 **73.2%**，宏平均 F1 **0.665**
- 分来源：AffectNet 65.4%，RAF-DB 79.4%，FER+ 80.5%

| 类别 | Precision | Recall | F1 |
|---|---|---|---|
| anger | 0.598 | 0.612 | 0.605 |
| contempt | 0.556 | 0.713 | 0.624 |
| disgust | 0.504 | 0.524 | 0.514 |
| fear | 0.492 | 0.624 | 0.550 |
| happy | 0.926 | 0.887 | 0.906 |
| neutral | 0.829 | 0.790 | 0.809 |
| sad | 0.641 | 0.608 | 0.624 |
| surprise | 0.701 | 0.668 | 0.684 |

![confusion](results/confusion_matrix.png)
![curves](results/training_curves.png)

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
