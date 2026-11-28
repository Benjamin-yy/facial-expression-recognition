import { FaceDetector, FilesetResolver } from "./vendor/mediapipe/vision_bundle.mjs";

const CLASSES = ["happy", "sad", "anger", "fear", "surprise", "disgust", "contempt"];   // 与模型输出顺序一致（7 类）
const ZH = { happy: "开心", sad: "悲伤", anger: "生气", fear: "恐惧", surprise: "惊讶", disgust: "厌恶", contempt: "轻蔑" };
const EMOJI = { happy: "😄", sad: "😢", anger: "😠", fear: "😨", surprise: "😲", disgust: "🤢", contempt: "😏" };
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
// 模型输入（名称与尺寸），由 model/config.json 覆盖；水平翻转 TTA 与集成已经做在 ONNX 图里，输出直接是 7 类概率
let INPUTS = [{ name: "input_224", size: 224 }];
const CROP_SCALE = 1.15;   // 人脸框放大比例，和训练数据的裁剪方式对齐
const SMOOTH = 0.6;        // 概率指数平滑，减少抖动

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), ctx = overlay.getContext("2d");
const status = $("status"), wrap = $("videoWrap");
const crop = document.createElement("canvas");
const cctx = crop.getContext("2d", { willReadFrequently: true });

let detector, session, stream, facing = "user", running = false, smoothed = null, busy = false;
let lastT = performance.now(), fps = 0;

// 概率条
const bars = $("bars");
CLASSES.forEach((c) => {
  const li = document.createElement("li"); li.id = "row-" + c;
  li.innerHTML = `<span>${EMOJI[c]} ${ZH[c]}</span><div class="bar"><span></span></div><span class="pct">0%</span>`;
  bars.appendChild(li);
});

async function fetchWithProgress(url, onp) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + " " + r.status);
  const total = +r.headers.get("content-length") || 0;
  if (!r.body || !r.body.getReader) return new Uint8Array(await r.arrayBuffer());
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; onp(n, total); }
  const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function init() {
  try {
    ort.env.wasm.wasmPaths = new URL("vendor/ort/", location.href).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    const cfg = await fetch("model/config.json").then(r => r.ok ? r.json() : null).catch(() => null);
    if (cfg && cfg.inputs) INPUTS = cfg.inputs;
    const show = (t) => { status.textContent = t; };
    show("正在下载表情模型…");
    const modelBuf = fetchWithProgress("model/emotion.onnx?v=kb0", (r, t) => {
      show(`正在下载表情模型… ${(r / 1048576).toFixed(1)}${t && r <= t ? " / " + (t / 1048576).toFixed(1) : ""} MB`);
    });
    const vision = FilesetResolver.forVisionTasks(new URL("vendor/mediapipe/wasm", location.href).href);
    session = await ort.InferenceSession.create(await modelBuf, { executionProviders: ["wasm"] });
    show("正在加载人脸检测…");
    const mkDetector = async (delegate) => FaceDetector.createFromOptions(await vision, {
      baseOptions: { modelAssetPath: "model/blaze_face_short_range.tflite", delegate },
      runningMode: "IMAGE", minDetectionConfidence: 0.5,
    });
    const forceCPU = new URLSearchParams(location.search).has("cpu");
    try { if (forceCPU) throw new Error("cpu"); detector = await mkDetector("GPU"); } catch (e) { console.warn("GPU 不可用，改用 CPU 人脸检测", e); detector = await mkDetector("CPU"); }
    status.textContent = "模型已就绪。开启摄像头或上传一张照片。";
    fetch("model/metrics.json").then(r => r.ok ? r.json() : null).then(m => {
      if (m && m.test_acc) $("accLine").textContent = `测试集准确率：${(m.test_acc * 100).toFixed(1)}%（7 类，共 ${m.test_count} 张去重后的测试图片；宏平均 F1 ${(m.macro_f1 * 100).toFixed(1)}%）。`;
    }).catch(() => {});
  } catch (e) {
    console.error(e); status.textContent = "模型加载失败：" + e.message;
  }
}

async function startCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
  } catch (e) {
    status.textContent = "无法打开摄像头：" + e.message + "（需要 HTTPS 并允许摄像头权限）"; return;
  }
  video.srcObject = stream; await video.play();
  $("placeholder").style.display = "none";
  const img = wrap.querySelector("img"); if (img) img.remove();
  wrap.classList.toggle("mirror", facing === "user");
  $("switchBtn").disabled = false; $("startBtn").textContent = "停止";
  smoothed = null;
  if (!running) { running = true; requestAnimationFrame(loop); }
}

function stopCamera() {
  running = false;
  if (stream) stream.getTracks().forEach((t) => t.stop()); stream = null;
  $("startBtn").textContent = "开启摄像头"; $("switchBtn").disabled = true;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

function softmax(a) { const m = Math.max(...a); const e = a.map((v) => Math.exp(v - m)); const s = e.reduce((x, y) => x + y, 0); return e.map((v) => v / s); }

async function classify(source, box) {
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

function render(probs) {
  let top = 0; probs.forEach((v, k) => { if (v > probs[top]) top = k; });
  CLASSES.forEach((c, k) => {
    const li = $("row-" + c); li.classList.toggle("top", k === top);
    li.querySelector(".bar > span").style.width = (probs[k] * 100).toFixed(1) + "%";
    li.querySelector(".pct").textContent = Math.round(probs[k] * 100) + "%";
  });
  $("topEmoji").textContent = EMOJI[CLASSES[top]];
  $("topLabel").textContent = `${ZH[CLASSES[top]]} · ${CLASSES[top]}`;
  $("topConf").textContent = `置信度 ${(probs[top] * 100).toFixed(1)}%`;
  return top;
}

function drawBox(box, label, W, H) {
  overlay.width = W; overlay.height = H; ctx.clearRect(0, 0, W, H);
  if (!box) return;
  ctx.lineWidth = Math.max(2, W / 200); ctx.strokeStyle = "#3ecf8e";
  ctx.strokeRect(box.originX, box.originY, box.width, box.height);
  if (label) {
    const mirror = wrap.classList.contains("mirror");
    ctx.save(); ctx.font = `bold ${Math.max(16, W / 28)}px sans-serif`;
    const tw = ctx.measureText(label).width, th = Math.max(16, W / 28) + 8;
    let x = box.originX, y = Math.max(0, box.originY - th);
    if (mirror) { ctx.translate(W, 0); ctx.scale(-1, 1); x = W - box.originX - box.width; }
    ctx.fillStyle = "rgba(62,207,142,.9)"; ctx.fillRect(x, y, tw + 12, th);
    ctx.fillStyle = "#08130d"; ctx.fillText(label, x + 6, y + th - 8); ctx.restore();
  }
}

async function loop() {
  if (!running) return;
  if (!busy && video.readyState >= 2) {
    busy = true;
    try {
      const W = video.videoWidth, H = video.videoHeight;
      const det = detector.detect(video).detections;
      if (det.length) {
        const best = det.reduce((a, b) => (a.boundingBox.width > b.boundingBox.width ? a : b)).boundingBox;
        const p = await classify(video, best);
        smoothed = smoothed ? smoothed.map((v, k) => SMOOTH * v + (1 - SMOOTH) * p[k]) : p;
        const top = render(smoothed);
        drawBox(best, `${EMOJI[CLASSES[top]]} ${ZH[CLASSES[top]]} ${Math.round(smoothed[top] * 100)}%`, W, H);
      } else {
        drawBox(null, null, W, H); $("topConf").textContent = "未检测到人脸";
      }
      const now = performance.now(); fps = 0.9 * fps + 0.1 * (1000 / (now - lastT)); lastT = now;
      $("meta").textContent = `${fps.toFixed(0)} FPS · ${det.length} 张人脸 · ${ort.env.wasm.numThreads} 线程`;
    } catch (e) { console.error(e); }
    busy = false;
  }
  requestAnimationFrame(loop);
}

async function runOnImage(file) {
  stopCamera();
  const img = new Image(); img.src = URL.createObjectURL(file); await img.decode();
  wrap.classList.remove("mirror"); $("placeholder").style.display = "none";
  video.srcObject = null;
  const old = wrap.querySelector("img"); if (old) old.remove();
  img.style.zIndex = 0; wrap.insertBefore(img, overlay);
  const det = detector.detect(img).detections;
  if (!det.length) { drawBox(null, null, img.naturalWidth, img.naturalHeight); status.textContent = "这张图片里没有检测到人脸。"; return; }
  const best = det.reduce((a, b) => (a.boundingBox.width > b.boundingBox.width ? a : b)).boundingBox;
  const p = await classify(img, best); const top = render(p);
  drawBox(best, `${EMOJI[CLASSES[top]]} ${ZH[CLASSES[top]]} ${Math.round(p[top] * 100)}%`, img.naturalWidth, img.naturalHeight);
  status.textContent = `检测到 ${det.length} 张人脸，显示最大的一张。`;
}

$("startBtn").onclick = () => (running ? stopCamera() : startCamera());
$("switchBtn").onclick = () => { facing = facing === "user" ? "environment" : "user"; startCamera(); };
$("fileInput").onchange = (e) => e.target.files[0] && runOnImage(e.target.files[0]);
init();
