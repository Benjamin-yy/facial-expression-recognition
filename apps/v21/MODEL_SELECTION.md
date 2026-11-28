# v2.1 模型选型记录（2026-11-28）

用户要求：不用本项目之前训练的权重；从作者公开模型直接下载；固定七类（含 neutral、不含 contempt）；兼顾手机速度。

## 结论

主模型：**DDAMFN++ 作者公开 AffectNet-7 检查点**，输入 112×112。默认选择它，另提供 EmotiEffLib 的 MobileFaceNet MTL 极速档。新版不使用 EfficientNet-B0，也不加载原 v2.0 的训练模型。

DDAMFN++ 并非 2026 年首发方法，不能将它宣传成“全球最新最好”。这是综合公开权重、七类匹配和手机部署条件的选择。v2.1 没有复跑完整 AffectNet 测试集；导出一致性和推理耗时验证不能替代精度评估。

## 查阅的研究与公开资源

| 方法 | 时间 | 可获取情况 | 取舍 |
|---|---|---|---|
| OQ-FERNet / MobileNetV4-Conv-S | PLOS ONE 2026 | 作者仓库有网络、训练和测试代码，本次检查未找到已训练检查点，Releases 为空 | 不把随机初始化网络当成训练好的模型 |
| LibreFace 2.0 | FG 2026 | 提供 RepVGG/ResNet 等权重及 ONNX 获取途径；研究用途许可 | 关注跨域及 AU 分析，不能据此认定七类表情和手机速度均优于选定模型 |
| OpenFace 3.0 | FG 2025 | 多任务权重可下载，含关键点、视线和 AU 分析 | 整体约 29.4M 参数，面向综合分析；本次只需七类分类，额外任务增加成本 |
| DDAMFN++ | DDAMFN（2023）的作者增强实现 | 原生七类检查点直接存于作者 GitHub，约 17.5 MB，112×112 输入 | 采用；混合卷积和双方向注意力，适合此次分类任务 |
| EmotiEffLib MobileFaceNet MTL | 维护中的 EmotiEffLib，ACM MM 2026 工具库论文 | 原生 ONNX 约 8.3 MB，112×112 | 极速备选，保留所需七类 logits 后重新 softmax；不宣称精度优于 DDAMFN++ |

DDAMFN 原论文报告 AffectNet-7 为 67.03%；本次下载的 DDAMFN++ 文件名及作者记录为 67.1%，不冒用其他检查点的最优指标。EmotiEffLib 的 EfficientNet-B0 MTL 文档报告 AffectNet-7 为 64.94%，但跨论文协议、对齐和数据划分可能不同，因此这些数值只是选型参考，不能视为本项目同条件提升，更不能与 v2.0 的混合测试集 83.3% 直接比较。

## 权重与导出

- DDAMFN++：`SainingZhang/DDAMFN`，commit `cebfe5c5969b7d1fd64ecd775e318d3834ca76bb`。
- 检查点：`DDAMFN++/checkpoints_ver2.0/affecnet7_epoch19_acc0.671.pth`。
- Git blob SHA：`a2399a1346f184f12725b37b3969bcc41529cdec`。
- 原始输出：neutral、happy、sad、surprise、fear、disgust、angry。
- 新版重排索引：`[6,5,4,1,2,3,0]`，然后 softmax。没有训练或改造已学习权重。
- MobileFaceNet：`sb-ai-lab/EmotiEffLib` 固定 commit，源文件、哈希和预处理参数写入其 config.json。
- 输出均严格固定为 `anger / disgust / fear / happiness / sadness / surprise / neutral`。
- 构建记录 validation.json 包含文件 SHA-256、导出一致性和构建服务器 CPU 推理耗时；服务器耗时不是手机真机结果。

## 来源

- [DDAMFN 原论文](https://www.mdpi.com/2079-9292/12/17/3595)
- [DDAMFN++ 作者代码与检查点](https://github.com/SainingZhang/DDAMFN/tree/main/DDAMFN%2B%2B)
- [OQ-FERNet 论文](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0359554)
- [OQ-FERNet 作者代码](https://github.com/jiahao001-j/OQ-FERNet)
- [LibreFace 2.0 作者项目](https://github.com/ihp-lab/LibreFace)
- [OpenFace 3.0 论文](https://arxiv.org/abs/2506.02891)
- [EmotiEffLib 作者项目](https://github.com/sb-ai-lab/EmotiEffLib)

## 使用声明

下载和导出的模型来源保持可追溯。EmotiEffLib 代码使用 Apache-2.0；DDAMFN 仓库未明确给出统一的软件许可，不因“可以下载”就声称允许任意商业使用。本版本用于用户的研究和个人项目，随包保留作者、论文、权重来源说明；商业发布前应核对上游代码、权重和数据集的使用条件。
