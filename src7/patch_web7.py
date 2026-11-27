js=open('app.js').read()
rep=[
('const CLASSES = ["anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"];',
 'const CLASSES = ["happy", "sad", "anger", "fear", "surprise", "disgust", "contempt"];   // 与模型输出顺序一致（7 类）'),
('const ZH = { anger: "生气", contempt: "轻蔑", disgust: "厌恶", fear: "恐惧", happy: "开心", neutral: "平静", sad: "悲伤", surprise: "惊讶" };',
 'const ZH = { happy: "开心", sad: "悲伤", anger: "生气", fear: "恐惧", surprise: "惊讶", disgust: "厌恶", contempt: "轻蔑" };'),
('const EMOJI = { anger: "😠", contempt: "😏", disgust: "🤢", fear: "😨", happy: "😄", neutral: "😐", sad: "😢", surprise: "😲" };',
 'const EMOJI = { happy: "😄", sad: "😢", anger: "😠", fear: "😨", surprise: "😲", disgust: "🤢", contempt: "😏" };'),
('const SIZE = 96, MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];',
 'const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];\n// 模型输入（名称与尺寸），由 model/config.json 覆盖；水平翻转 TTA 与集成已经做在 ONNX 图里，输出直接是 7 类概率\nlet INPUTS = [{ name: "input_224", size: 224 }];'),
('const crop = document.createElement("canvas"); crop.width = crop.height = SIZE;\n',
 'const crop = document.createElement("canvas");\n'),
('''    const [vision, sess] = await Promise.all([
      FilesetResolver''','''    const cfg = await fetch("model/config.json").then(r => r.ok ? r.json() : null).catch(() => null);
    if (cfg && cfg.inputs) INPUTS = cfg.inputs;
    const [vision, sess] = await Promise.all([
      FilesetResolver'''),
('（8 类，共 ${m.test_count} 张测试图片）','（7 类，共 ${m.test_count} 张去重后的测试图片；宏平均 F1 ${(m.macro_f1 * 100).toFixed(1)}%）'),
]
for a,b in rep:
    assert a in js, a; js=js.replace(a,b)
s=js.index('async function classify('); e=js.index('function render(')
js=js[:s]+'''async function classify(source, box) {
  // 正方形裁剪 + 放大，按每个子模型的输入尺寸各裁一次
  const cx = box.originX + box.width / 2, cy = box.originY + box.height / 2;
  const side = Math.max(box.width, box.height) * CROP_SCALE;
  const feeds = {};
  for (const { name, size } of INPUTS) {
    crop.width = crop.height = size;
    cctx.drawImage(source, cx - side / 2, cy - side / 2, side, side, 0, 0, size, size);
    const px = cctx.getImageData(0, 0, size, size).data;
    const n = size * size, data = new Float32Array(3 * n);
    for (let j = 0; j < n; j++) for (let c = 0; c < 3; c++) data[c * n + j] = (px[j * 4 + c] / 255 - MEAN[c]) / STD[c];
    feeds[name] = new ort.Tensor("float32", data, [1, 3, size, size]);
  }
  const out = await session.run(feeds);   // 图内：原图 + 翻转平均，多模型加权平均
  return Array.from(out.probs.data.slice(0, CLASSES.length));
}

'''+js[e:]
for t in ["neutral","SIZE","slice(0, 8)","8 类"]: assert t not in js, t
open('app.js','w').write(js)
