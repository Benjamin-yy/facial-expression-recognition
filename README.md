# 灵犀EmoNexus 3.3

端侧七类表情识别与观察手记，支持 Android、Windows 和网页。

[下载 3.3](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v3.3) · [在线试用](https://benjamin-yy.github.io/facial-expression-recognition/) · [历史版本](https://github.com/Benjamin-yy/facial-expression-recognition/releases) · [使用说明](apps/v33/USAGE.md)

## 3.3 更新

- 界面与页面优化：Android、Windows、网页统一配色、圆角卡片、间距与字号；结果卡片显示更大的表情图标与得分条／圆环，概率条平滑过渡。
- 空状态、历史、回顾、设置、关于页与观察手记报告重新整理；网页新增首页介绍区与清楚的 3.3 下载按钮，手机与桌面响应式布局。
- 模型与功能不变：仍是 3.1 的极速模型（SHA-256 `32bb1c72…a3f07c`，逐字节相同），3.2 的全部功能保留。详见 [3.3 发布说明](apps/v33/RELEASE_NOTES.md)。

## 3.2 更新（历史）

- 只保留一个模型：3.1 的极速模型 EmotiEffLib MobileFaceNet（112px，SHA-256 `32bb1c72…a3f07c`），与 3.1 逐字节相同，未训练、校准、量化或更换；移除 MobileViT 与“智能／省电”模型切换。
- “省电”改为频率开关：同一模型，每秒最多识别 5 次。
- 识别时保持屏幕常亮、观察计时（已用／剩余）、“表情占比”前三名、更清晰的首屏与相机权限引导、网页 CSV 导出。
- 3.1 的界面、报告、历史、导出与安卓稳定配置全部保留。详见 [3.2 发布说明](apps/v32/RELEASE_NOTES.md)。

## 3.1 修订（历史）

- 使用 EmotiEffLib 官方仓库发布、Apache-2.0 许可覆盖的外部预训练 ONNX 模型；未训练或拟合新模型。保留上游许可、固定提交、原权重摘要和转换说明。
- 智能模式依据选型演员上的宏 F1 优先选择模型，省电模式使用轻量模型并限制到每秒最多五次。相同权重只存储一份；模式由用户明确选择。
- 移除 3.0 的 CMNet、FER2013 SWSL 随包权重与灰度／尺寸路由；七类结果、报告和历史记录的契约不变。
- 模型转换等价性、完整性摘要、Windows 打包后运行、浏览器 WASM、安卓原生 ONNX 推理分别验证。
- 安卓重用像素与输入缓冲，减少每帧分配；保留原生相机预览与只处理最新帧的方式。针对原生测试发现的 XNNPACK 建会话崩溃，3.1 使用已验证的 CPU 执行配置。
- 保留定时观察、关键时刻标记、可拖动时间轴、七维画像、变化路径、历史对比和 HTML／PNG／JSON／CSV 导出。

## 彩色验证范围

使用 RAVDESS 官方 Zenodo 发布的彩色语音视频，许可为 CC BY-NC-SA 4.0。固定协议覆盖 24 位演员、312 段视频；演员 01–08 用于选型，09–24 的 208 段视频用于最终测试。只使用七种目标类别，排除 calm；每段取固定的三个时间位置，平均得分后按视频计分。未用测试演员选择模型，未训练模型，未调整测试标签。

[测试协议与样本摘要](docs/model/v31/color-manifest.json) · [逐类结果与混淆矩阵](docs/model/v31/color-audit.json) · [原始预测与标签](docs/model/v31/color-predictions.json) · [模型与授权核验](docs/model/v31/verification.json)

这是受控拍摄、演员表演的彩色跨数据集测试。AffectNet／RAF-DB 官方数据未获授权，因此未进行这些数据集的复测。上游全部预训练数据的重叠不能穷尽核验。安卓原生测试运行于 x86 模拟器，未取得实体手机帧率、功耗或实际摄像头准确率。历史 B0/B2 的“80% 多”未作为参考。

数据来源：Livingstone & Russo (2018), [RAVDESS](https://zenodo.org/records/1188976), DOI 10.5281/zenodo.1188976。测试视频和帧不随软件分发，安装包中的模型没有使用它们训练。

## 历史版本

v1.0、v2.0、v2.1、v2.2、v3.0 的标签和原安装包均保留。3.1 的发布前后会实际下载全部历史安装包并校验摘要。3.0 中 CMNet 权重的再分发许可未确认；3.1 已替换该组件，历史版本不构成对其授权状态的确认。

## 选型结果说明

本次选型集上 MobileViT 宏 F1 为 0.5904，MobileFaceNet 为 0.5552；额外筛选的 LibreFace 2.0 为 0.4444，固定等权联合判别为 0.5721，因此未采用这两项额外方案。最终测试集上，MobileViT 为 48.56%，MobileFaceNet 为 50.48%，3.0 的 CMNet 对照为 48.08%。演员聚类配对区间包含零，尚无统计证据支持“准确率显著提升”。3.1 是授权、运行兼容性、包体和验证流程的修订版。
