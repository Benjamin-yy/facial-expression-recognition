# 灵犀EmoNexus 3.3

Android 安装名称：灵犀EmoNexus。Windows 请完整解压 ZIP，打开 EmoNexus.exe。网页版可直接在浏览器中使用。

- 只有一个模型：3.1 的极速模型（EmotiEffLib MobileFaceNet，112px，约 4.2 MB），全部在本机运行，画面不会上传。
- 顶部“极速／省电”：极速按设置的帧率识别；省电仍用同一模型，只把识别降到每秒最多 5 次。切换即时生效，不重新加载模型。
- 实时识别支持前后镜头切换、照片识别和一键截图；结果卡片在画面下方，不遮挡摄像头，显示表情、得分和得分条。
- 识别时默认保持屏幕常亮，可在设置中关闭。
- 观察方式支持日常（显示已用时长）、30 秒、60 秒和 3 分钟（显示剩余秒数）；“＋ 标记”记录关键时刻。
- 洞察提供七类分布、时间轴、画像，以及“表情占比”前三名；回顾支持历史、近七天概览与两次观察对比。
- 报告支持时间轴拖动与 HTML／PNG／JSON／CSV 导出，可打印为 PDF；网页版可“导出时间轴 CSV”。
- 相机权限被拒绝时会说明原因，并可一键前往系统设置；也可继续用照片识别。
- 七类固定为 anger / disgust / fear / happiness / sadness / surprise / neutral。
- 模型来源与完整许可位于 model/NOTICE.txt 和 model/EmotiEffLib-LICENSE.txt；模型校验信息位于 model/model-manifest.json。

旧版本继续在 GitHub Releases 下载；升级沿用应用身份与签名，历史记录与设置保留。
