import { FaceDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const CLASSES = ["anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"];
const ZH = { anger: "生气", contempt: "轻蔑", disgust: "厌恶", fear: "恐惧", happy: "开心", neutral: "平静", sad: "悲伤", surprise: "惊讶" };
const EMOJI = { anger: "😠", contempt: "😏", disgust: "🤢", fear: "😨", happy: "😄", neutral: "😐", sad: "😢", surprise: "😲" };
const SIZE = 96, MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const CROP_SCALE = 1.15;   // 人脸框放大比例，和训练数据的裁剪方式对齐
const SMOOTH = 0.6;        // 概率指数平滑，减少抖动

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), ctx = overlay.getContext("2d");
const status = $("status"), wrap = $("videoWrap");
const crop = document.createElement("canvas"); crop.width = crop.height = SIZE;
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

async function init() {
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
    const [vision, sess] = await Promise.all([
      FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"),
      ort.InferenceSession.create("model/emotion.onnx", { executionProviders: ["wasm"] }),
    ]);
    session = sess;
    detector = await FaceDetector.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        delegate: "GPU",
      },
      runningMode: "IMAGE", minDetectionConfidence: 0.5,
    });
    status.textContent = "模型已就绪。开启摄像头或上传一张照片。";
    fetch("model/metrics.json").then(r => r.ok ? r.json() : null).then(m => {
      if (m && m.test_acc) $("accLine").textContent = `测试集准确率：${(m.test_acc * 100).toFixed(1)}%（8 类，共 ${m.test_count} 张测试图片）。`;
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
  // 正方形裁剪 + 放大
  const cx = box.originX + box.width / 2, cy = box.originY + box.height / 2;
  const side = Math.max(box.width, box.height) * CROP_SCALE;
  cctx.drawImage(source, cx - side / 2, cy - side / 2, side, side, 0, 0, SIZE, SIZE);
  const px = cctx.getImageData(0, 0, SIZE, SIZE).data;
  const n = SIZE * SIZE, data = new Float32Array(2 * 3 * n);   // batch 2: 原图 + 水平翻转 (TTA)
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const i = (y * SIZE + x) * 4, j = y * SIZE + x, jf = y * SIZE + (SIZE - 1 - x);
    for (let c = 0; c < 3; c++) {
      const v = (px[i + c] / 255 - MEAN[c]) / STD[c];
      data[c * n + j] = v; data[3 * n + c * n + jf] = v;
    }
  }
  const out = await session.run({ input: new ort.Tensor("float32", data, [2, 3, SIZE, SIZE]) });
  const l = out.logits.data, p1 = softmax(Array.from(l.slice(0, 8))), p2 = softmax(Array.from(l.slice(8, 16)));
  return p1.map((v, k) => (v + p2[k]) / 2);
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
      $("meta").textContent = `${fps.toFixed(0)} FPS · ${det.length} 张人脸`;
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
