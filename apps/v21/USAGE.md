# EmoNexus v2.1 使用说明

## Windows

完整解压 Windows ZIP，双击 EmoNexus.exe。选择照片或开启摄像头；停止时自动生成报告。报告及截图保存在用户的 Documents/EmoNexus 目录。点“打开 / 导出分析报告”用浏览器查看 HTML，支持打印成 PDF。

顶部可切换 DDAMFN++ 和 MobileFaceNet。点击“使用自己的模型”，选择包含 emotion.onnx 和 config.json 的文件夹。类别及顺序必须为 anger、disgust、fear、happiness、sadness、surprise、neutral；inputs、mean、std 等须与新模型相符。配置示例在 Models ZIP 中。不改动原来的模型文件夹。

## Android

安装 APK 后，点顶部模型名称选择模型，允许相机权限即可实时识别；相册识别不需要相机权限。向下滑动查看时间轴和七维画像。点“停止”结束当前记录并自动保存分析报告；点“查看 / 导出报告”预览、保存画像或分享 HTML/PNG/JSON 文件。

Android 10 及以上，截图一键保存到相册 Pictures/EmoNexus。Android 7–9 保存至应用的图片目录，并打开系统分享面板，便于另存或发送。报告自动保存于应用私有目录；卸载前请通过分享导出需要保留的报告。v2.1 使用独立包名，v2.0 可以同时安装。

本版本为个人研究用 APK，使用 Android SDK 开发签名；CI 缓存签名身份以便后续构建保持一致，缓存丢失后重新生成的安装包可能需要卸载旧 v2.1 再安装。v2.0 独立保留，不受影响。用于商店分发时应改用用户自己的正式签名。

## 统计口径

时间轴每 0.5 秒采样一次，灰色表示未检测到人脸。七维图使用有效采样的平均预测概率；主表情占比是各类别成为最大概率类别的采样比例，并非情绪持续时间。未检测到人脸会打断类别切换计数。预测稳定度为 1 减去相邻有效概率分布的平均总变差距离；只有一张照片时显示样本不足。模型和镜头切换会新建一次记录，避免混合不同来源。

## 回到自己的 v2.0 模型

旧安装包仍在 v2.0 Release；旧代码在 archive/v2.0-original。原来的 docs/model、models/best_model.pt 和 src/src7 均保留。旧模型包含 contempt、缺少 neutral，不能只改类别名称后当作新版七类模型使用。继续使用旧模型时直接打开 v2.0 应用。
