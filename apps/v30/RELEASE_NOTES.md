# 灵犀EmoNexus 3.0

- 固定七类表情：anger / disgust / fear / happiness / sadness / surprise / neutral。结果、多人标签、时间轴、画像和导出统一使用同一套类别。
- 新增智能推理：CMNet（IEEE TIP 2026）处理较清晰的人脸，小于 112px 或接近灰度的人脸使用独立发布的 SWSL ResNet-18 低清优化权重；省电模式仅使用后者。本次不训练模型、不使用本项目旧 B0/B2 权重。SWSL 不是新架构，不将其包装成 2026 年新论文模型。
- 新增 30 秒、60 秒、3 分钟定时观察，关键时刻标记。
- 全新离线观察手记：可拖动时间轴、逐时刻七类得分、变化路径矩阵、标记回看，支持 HTML / PNG / JSON / CSV。
- 近七天概览、历史记录和两次观察对比，按原始类别名称兼容旧记录。
- 简洁圆角界面、深色模式、小屏与平板适配，安卓预览独立于模型推理，后台自动停止相机。
- Android 安装名称：灵犀EmoNexus（不带版本号）。Android 签名与 v2.2 一致，支持覆盖升级。

附件仅有 Android APK 和 Windows x64 ZIP；Source code 为 GitHub 自动提供。

[v2.2](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v2.2) · [v2.1](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v2.1) · [v2.0](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v2.0) · [v1.0](https://github.com/Benjamin-yy/facial-expression-recognition/releases/tag/v1.0) 均完整保留。
