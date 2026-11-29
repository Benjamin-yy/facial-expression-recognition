# 灵犀EmoNexus 3.0

端侧七类表情识别与观察手记，支持 Android、Windows 和网页。

[下载 3.0](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v3.0) · [历史版本](https://github.com/Benjamin-yy/facial-expression-recognition/releases) · [使用说明](apps/v30/USAGE.md)

## 识别、洞察与回顾

- 智能模式：2026 年 CMNet 官方权重与低清人脸自适应路由；省电模式：独立发布的 SWSL ResNet-18 权重。没有使用旧版自训练 B0/B2，也没有训练新模型。
- 类别固定为 anger / disgust / fear / happiness / sadness / surprise / neutral。无轻蔑或程度标签。
- 定时观察、关键时刻标记、七维画像、可拖动时间轴、表情变化路径。
- 近七天概览、两次观察对比，支持 HTML、PNG、JSON、CSV 导出。
- 响应式布局、深色外观、原生相机预览与后台推理。

## 模型与验证

CMNet 出自 IEEE Transactions on Image Processing 2026，代码及权重来自 [作者仓库](https://github.com/hellloxiaotian/CMNet)。低清配置采用 [外部 SWSL ResNet-18 检查点](https://github.com/TyomPapiyan/fer2013-emotion-scanner)，架构不是 2026 年的新发明。两者均从发布者直接下载并固定摘要，转换为七类 ONNX，不做拟合训练。

完整原始 FER2013 PrivateTest 的 3,589 张图片用于重新评测；报告列出准确率、宏 F1、逐类召回率、混淆矩阵、95% 区间和运行环境。旧 B0/B2 的“80% 多”不作为可靠基准，也不用于本版提升声明。手机实时准确率与帧率不以桌面或云端数字代替。

[可复现模型流程](apps/v30/) · [验证工作流](.github/workflows/build-v30.yml)

## 历史版本

v1.0、v2.0、v2.1、v2.2 的 Release、标签和安装包保留原样。3.0 使用独立标签，不改写旧模型。发布流程会实际下载全部旧安装包并校验 SHA-256。


### 本次独立评测

原始 FER2013 PrivateTest：3,589 张；只评估裁剪人脸，不等同于手机摄像头准确率。

| 配置 | 准确率 | 宏 F1 |
|---|---|---|
| CMNet-AffectNet7 | 55.28% | 0.5058 |
| SWSL-LowResolution | 72.56% | 0.7146 |

智能配置对灰度/低清图片路由到 SWSL；CMNet 作为 2026 研究模型用于细节较好的彩色人脸。此表明确展示各模型结果，不宣称新论文模型在所有数据上更准确。
