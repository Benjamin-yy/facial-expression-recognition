## EmoNexus（灵犀）v2.1

### 下载
- **EmoNexus-v2.1-Windows-x64.zip**：Windows 10/11 64 位，完整解压后运行 `EmoNexus.exe`。
- **EmoNexus-v2.1-Android.apk**：Android 7.0 及以上，支持 arm64 / armv7。
- **EmoNexus-v2.1-Models.zip**：两套作者公开权重导出的 ONNX、配置、来源和验证记录。

### 新模型与类别
- 主模型改为 **DDAMFN++ AffectNet-7 作者公开检查点**，112×112 输入；不使用本项目 v2.0 的自训练权重，也不使用 EfficientNet-B0。
- 另提供 **MobileFaceNet MTL 极速档**，按设备性能在应用内切换。
- 最终类别及顺序：`anger / disgust / fear / happiness / sadness / surprise / neutral`。
- 两套模型均在 GitHub 构建阶段下载作者权重，校验固定版本和文件哈希，再验证导出前后的推理一致性。
- 这是对公开可下载模型的部署选择，**不宣称它是 2026 年全球最新或所有场景最准确的模型**。详见源码 `apps/v21/MODEL_SELECTION.md`。

### 新功能
- **Emotion Timeline**：实时颜色时间轴，每 0.5 秒采样，界面显示最近 90 秒；完整采样进入报告。
- **Emotion Portrait**：停止摄像头或完成照片识别后，自动保存七维表情分布、雷达图、平均分类置信度、预测变化及时间轴。
- **一键截图**：保存当前结果；报告可导出为 HTML、PNG 和 JSON，均在本机处理。
- 紫灰配色、简洁卡片、可滚动手机页面、桌面实时识别与画像分页。

### 保留 v2.0
- v2.0 的 Release、标签、`docs/model/` 和原训练权重保留。
- 完整旧代码另存 `archive/v2.0-original` 分支。
- Android v2.1 使用独立包名 `io.github.benjaminyy.fer.v21`，可与 v2.0 并存。
- Windows v2.1 解压到独立目录即可并存；v2.1 可选择自己的七类模型文件夹。

### 使用与验证说明
- 本机推理，画面不上传；多人画面分析最大人脸。
- 模型分类置信度不等于情绪强度；画像仅描述本次表情观察，不用于人格推断或心理诊断。
- 已在构建流程验证：原始权重哈希、七类输出映射、PyTorch/ONNX 一致性、会话统计测试、Android 单元测试、Windows 打包自检。
- 真机摄像头帧率会随设备、光照、人脸姿态而变化，不能把云端 CPU 测速当作手机实测。
