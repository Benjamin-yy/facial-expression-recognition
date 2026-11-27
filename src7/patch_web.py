"""更新 docs/app.js 与 index.html 为 7 类新模型。"""
import re, json, sys
R = "/workspace/work/repo/docs"
js = open(f"{R}/app.js").read()
js = js.replace('const CLASSES = ["anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"];',
                'const CLASSES = ["happy", "sad", "anger", "fear", "surprise", "disgust", "contempt"];   // 与模型输出顺序一致 (7 类, 无 neutral)')
js = js.replace('const ZH = { anger: "生气", contempt: "轻蔑", disgust: "厌恶", fear: "恐惧", happy: "开心", neutral: "平静", sad: "悲伤", surprise: "惊讶" };',
                'const ZH = { happy: "开心", sad: "悲伤", anger: "生气", fear: "恐惧", surprise: "惊讶", disgust: "厌恶", contempt: "轻蔑" };')
js = js.replace('const EMOJI = { anger: "😠", contempt: "😏", disgust: "🤢", fear: "😨", happy: "😄", neutral: "😐", sad: "😢", surprise: "😲" };',
                'const EMOJI = { happy: "😄", sad: "😢", anger: "😠", fear: "😨", surprise: "😲", disgust: "🤢", contempt: "😏" };')
js = js.replace('const SIZE = 96, MEAN', 'const SIZE = 224, MEAN')   # HSEmotion EfficientNet-B0 输入 224x224, ImageNet 归一化
js = js.replace('p1 = softmax(Array.from(l.slice(0, 8))), p2 = softmax(Array.from(l.slice(8, 16)));',
                'K = CLASSES.length, p1 = softmax(Array.from(l.slice(0, K))), p2 = softmax(Array.from(l.slice(K, 2 * K)));')
js = js.replace('（8 类，共 ${m.test_count} 张测试图片）', '（7 类，共 ${m.test_count} 张去重后的测试图片；宏平均 F1 ${(m.macro_f1 * 100).toFixed(1)}%）')
for s in ["neutral", "SIZE = 96", "slice(0, 8)", "8 类"]:
    assert s not in js, s
open(f"{R}/app.js", "w").write(js)
