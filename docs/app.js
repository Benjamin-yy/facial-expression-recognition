// 灵犀 EmoNexus 4.0 · web. One model (the 3.1 fast MobileFaceNet). Same model file, preprocessing and label rules as the Windows / Android apps.
import { FaceDetector, FilesetResolver } from "./vendor/mediapipe/vision_bundle.mjs";
import { MotionExplainer, samplePatch, eyesFromBox, explain, isMicro, syntheticPatch, GROUP_ZH, REGION_ZH, REGIONS, KEYS, P as PATCH } from "./motion.js?v=40";

const CLASSES = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"];
const ZH = ["生气", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静"];
const EMOJI = ["😠", "🤢", "😨", "😊", "😢", "😮", "😐"];
const COLORS = ["#e5737a", "#72ad86", "#9d86c6", "#eeb44f", "#6f97cc", "#ef9a6b", "#9aa3b5"];
const N = CLASSES.length, NEUTRAL = 6;
const MODEL_V = "40";
const PRESET = "fast";   // 4.0 ships exactly one model (the 3.1 fast model, unchanged)
const ECO_FPS = 5;       // power saving: same model, lower inference frequency

const $ = (id) => document.getElementById(id);
const video = $("video"), still = $("still"), overlay = $("overlay"), octx = overlay.getContext("2d");
const stage = $("stage"), statusEl = $("status");
const crop = document.createElement("canvas"), cctx = crop.getContext("2d", { willReadFrequently: true });

let epoch=0;
let detector, session, cfg, stream, facing = "user", running = false, busy = false, wakeLock = null;
let settings = Object.assign({ fps: 15, smooth: 1, multi: false, awake: true, motion: true,
  eco: localStorage.getItem("emx-preset-v30") === "fast" }, JSON.parse(localStorage.getItem("emx-settings") || "{}"));
let log = null, stabs = [], lastFaces = [], current = null, lastRun = 0, fps = 0, lastT = 0, lastView = { faces: [] };
// 4.0 运动解释层（实验）: no learned model, computed only on frames the emotion model already processes (省电 lowers it too)
const motion = new MotionExplainer(); let lastMotion = null, motionMs = 0;

// ---------------------------------------------------------------- stabiliser (EMA + vote + hysteresis + gate)
class Stabilizer {
  constructor(g, strength = 1) {
    this.alpha = Math.min(1, Math.max(0.05, (g.ema_alpha ?? 0.3) / strength));
    this.window = g.vote_window ?? 5; this.hold = Math.max(1, Math.round((g.hysteresis_frames ?? 3) * strength));
    this.minConf = g.min_confidence ?? 0.45; this.weakNeutral = g.weak_neutral ?? 0.25; this.reset();
  }
  reset() { this.ema = null; this.hist = []; this.shown = -1; this.pending = -1; this.pendingCount = 0; this.switches = 0; }
  gate(k,state,s) { return {k,state,p:s}; }
  update(p) {
    if (!p) { this.ema = null; this.hist = []; this.shown = -1; this.pending = -1; this.pendingCount = 0; return { k: -1, state: "none", p: null }; }
    const sum = p.reduce((a, b) => a + b, 0) || 1, q = p.map((v) => v / sum);
    this.ema = this.ema ? q.map((v, i) => this.alpha * v + (1 - this.alpha) * this.ema[i]) : q;
    const s = this.ema, top = argmax(s);
    this.hist.push(top); if (this.hist.length > this.window) this.hist.shift();
    const counts = {}; this.hist.forEach((k) => (counts[k] = (counts[k] || 0) + 1));
    const best = Math.max(...Object.values(counts)), tied = Object.keys(counts).filter((k) => counts[k] === best).map(Number);
    const vote = tied.includes(top) ? top : [...this.hist].reverse().find((k) => tied.includes(k));
    let state = "stable";
    if (this.shown < 0) this.shown = vote;
    else if (vote !== this.shown) {
      if (vote === this.pending) this.pendingCount++; else { this.pending = vote; this.pendingCount = 1; }
      if (this.pendingCount >= this.hold) { this.shown = vote; this.switches++; this.pending = -1; this.pendingCount = 0; } else state = "changing";
    } else { this.pending = -1; this.pendingCount = 0; }
    return this.gate(this.shown, state, s.slice());
  }
  single(p) { const sum = p.reduce((a, b) => a + b, 0) || 1, q = p.map((v) => v / sum); return this.gate(argmax(q), "stable", q); }
}
const argmax = (a) => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);
const friendly = (k,c) => ZH[k] || "—";
const headline = r => r?.p ? ZH[r.k] : "—";
const newStab = () => new Stabilizer(cfg.gate || {}, +settings.smooth);

// ---------------------------------------------------------------- session log (0.5 s samples)
class SessionLog {
  constructor(mode) { this.mode = mode; this.started = new Date(); this.t0 = performance.now(); this.samples = []; this.markers=[];this.title=$("sessionMode").selectedOptions[0].textContent;this.cached=null; }
  add(p, k, force, m, micro) {
    const t = (performance.now() - this.t0) / 1000;
    const last = this.samples[this.samples.length - 1];
    if (!force && last && t - last.t < 0.5) return false;
    const s = { t, p: p ? p.slice() : null, k: p ? k : -1 };
    if (p && m && m.ready && m.regions.every(Number.isFinite)) { s.m = m.regions.map((v) => Math.round(v * 1000) / 1000); s.h = Math.round(m.head * 100) / 100; s.mi = micro ? 1 : 0; }
    this.samples.push(s); this.cached=null;return true;
  }
  motionSummary() {
    const v = this.samples.filter((s) => s.p && s.m), groups = [0, 0, 0, 0];
    v.forEach((s) => [[0, 1], [2, 3], [4, 5, 6], [7, 8, 9, 10, 11]].forEach((idx, g) => (groups[g] += Math.max(...idx.map((i) => s.m[i])) / v.length)));
    return { n: v.length, micro: v.filter((s) => s.mi).length, groups };
  }
  summary() {
    if(this.cached)return this.cached;
    const v = this.samples.filter((s) => s.p), n = v.length, means = new Array(N).fill(0), shares = new Array(N).fill(0);
    let conf = 0, delta = 0, pairs = 0, flips = 0, prev = null, prevK = -1;
    for (const s of this.samples) {
      if (!s.p) { prev = null; continue; }
      s.p.forEach((x, i) => (means[i] += x / n)); shares[s.k] += 1 / n; conf += Math.max(...s.p) / n;
      if (prevK >= 0 && s.k !== prevK) flips++; prevK = s.k;
      if (prev) { delta += s.p.reduce((a, x, i) => a + Math.abs(x - prev[i]), 0) / 2; pairs++; }
      prev = s.p;
    }
    const minutes = n * 0.5 / 60;
    return this.cached = { n, duration: this.samples.length ? this.samples[this.samples.length - 1].t : 0, means, shares, conf,
      stability: pairs ? 1 - delta / pairs : null, flips, flipsPerMin: minutes >= 0.25 ? flips / minutes : null };
  }
  narrative() {
    const s = this.summary(); if (!s.n) return "本次没有检测到人脸，暂无可总结的记录。";
    const o = [...s.means.keys()].sort((a, b) => s.means[b] - s.means[a]);
    let t = `本次共记录 ${Math.round(s.duration)} 秒、${s.n} 个有效采样。模型输出以「${ZH[o[0]]}」为主（平均 ${Math.round(s.means[o[0]] * 100)}%），其次是「${ZH[o[1]]}」（${Math.round(s.means[o[1]] * 100)}%）。`;
    if (s.stability != null) t += `相邻采样的预测稳定度 ${Math.round(s.stability * 100)}%，表情${s.stability >= 0.9 ? "非常平稳" : s.stability >= 0.75 ? "较平稳" : "变化较多"}。`;
    if (s.flipsPerMin != null) t += `显示标签每分钟切换约 ${s.flipsPerMin.toFixed(1)} 次。`;
    const m = this.motionSummary();
    if (m.n) t += `运动解释层（实验）：${m.n} 个采样带有局部运动数据，其中 ${m.micro} 个为「微动」（模型判为平静时出现局部细微运动）；平均运动最明显的部位是「${GROUP_ZH[argmax(m.groups)]}」。这只是去除头部移动后的局部运动统计，不是微表情识别。`;
    return t;
  }
}

// ---------------------------------------------------------------- UI scaffolding
const bars = $("bars");
ZH.forEach((z, i) => {
  const li = document.createElement("li"); li.id = "row-" + i;
  li.innerHTML = `<span class="lab"><i style="background:${COLORS[i]}"></i>${z}</span><div class="bar"><span style="background:${COLORS[i]}"></span></div><span class="pct">0%</span>`;
  bars.appendChild(li);
});
GROUP_ZH.forEach((z, g) => { const d = document.createElement("div"); d.className = "mb"; d.innerHTML = `<span>${z}</span><i><b id="mb-${g}"></b></i>`; $("mbars").appendChild(d); });
$("legend").innerHTML = ZH.map((z, i) => `<span><i style="background:${COLORS[i]}"></i>${z}</span>`).join("");
document.querySelectorAll("#tabs button").forEach((b) => (b.onclick = () => {
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
  ["live", "timeline", "portrait"].forEach((t) => ($("tab-" + t).hidden = t !== b.dataset.t));
  drawTimeline(); drawRadar(); drawMotionMap();
}));
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const theme = localStorage.getItem("emx-theme"); if (theme) document.documentElement.dataset.theme = theme;
$("themeBtn").onclick = () => {
  const dark = document.documentElement.dataset.theme ? document.documentElement.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "light" : "dark"; localStorage.setItem("emx-theme", document.documentElement.dataset.theme);
  drawTimeline(); drawRadar();
};
const status = (t) => (statusEl.textContent = t);

async function fetchWithProgress(url, onp) {
  const r = await fetch(url); if (!r.ok) throw new Error(url + " " + r.status);
  const total = +r.headers.get("content-length") || 0;
  if (!r.body || !r.body.getReader) return new Uint8Array(await r.arrayBuffer());
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; onp(n, total); }
  const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out;
}

async function loadModel(p = PRESET) {
  if (session) { try { await session.release(); } catch (e) {} session = null; }
  cfg = await fetch(`model/v31/${p}/config.json?v=${MODEL_V}`).then((r) => r.json());
  if(JSON.stringify(cfg.classes)!==JSON.stringify(CLASSES))throw new Error("Seven-class contract required");
  const buf = await fetchWithProgress(new URL(`model/v31/${p}/${cfg.model_file}?v=${MODEL_V}`,location.href).href, (r, t) =>
    ($("head").textContent = `正在下载模型… ${(r / 1048576).toFixed(1)}${t ? " / " + (t / 1048576).toFixed(1) : ""} MB`));
  if(cfg.sha256){
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",buf)),v=>v.toString(16).padStart(2,"0")).join("");
    if(hash!==cfg.sha256)throw new Error("Model checksum mismatch");
  }
  session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
  const warmFeeds=Object.fromEntries(cfg.inputs.map(i=>[i.name,new ort.Tensor("float32",new Float32Array(3*i.size*i.size),[1,3,i.size,i.size])]));
  const warm=await session.run(warmFeeds);const scores=Array.from(warm[cfg.output].data);
  if(scores.length!==7||Math.abs(scores.reduce((a,b)=>a+b,0)-1)>.001)throw new Error("Seven-class output mismatch");
  Object.values(warmFeeds).forEach(t=>t.dispose?.());Object.values(warm).forEach(t=>t.dispose?.());
  stabs = [newStab(), newStab(), newStab()];
  paintEco();
}
function paintEco() { document.querySelectorAll("#presetSeg button").forEach((b) => b.classList.toggle("on", (b.dataset.p === "eco") === !!settings.eco)); }
function saveSettings() { localStorage.setItem("emx-settings", JSON.stringify(settings)); }
async function keepAwake(on) {
  try {
    if (on && settings.awake && "wakeLock" in navigator && !wakeLock) { wakeLock = await navigator.wakeLock.request("screen"); wakeLock.addEventListener("release", () => (wakeLock = null)); }
    else if (!on && wakeLock) { await wakeLock.release(); wakeLock = null; }
  } catch (e) { wakeLock = null; }
}

async function init() {
  try {
    ort.env.wasm.wasmPaths = new URL("vendor/ort/", location.href).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    await loadModel();
    const vision = await FilesetResolver.forVisionTasks(new URL("vendor/mediapipe/wasm", location.href).href);
    const mk = async (delegate) => FaceDetector.createFromOptions(vision, { baseOptions: { modelAssetPath: "model/blaze_face_short_range.tflite", delegate }, runningMode: "IMAGE", minDetectionConfidence: 0.5 });
    try { if (new URLSearchParams(location.search).has("cpu")) throw 0; detector = await mk("GPU"); } catch (e) { detector = await mk("CPU"); }
    $("head").textContent = "准备就绪"; $("sub").textContent = "开启摄像头实时识别，或选择一张照片";
    $("startBtn").disabled = false; status("模型已在本机加载 · " + cfg.name + "（极速）");
  } catch (e) { console.error(e); $("head").textContent = "模型加载失败"; status(e.message); }
}

// ---------------------------------------------------------------- preprocessing (same as apps): eye-level rotation + square crop
function cropTensor(source, det, size, W, H, config=cfg) {
  const cfg=config;
  const b = det.boundingBox, cx = b.originX + b.width / 2, cy = b.originY + b.height / 2;
  const side = Math.max(b.width, b.height) * (cfg.crop_scale || 1.25);
  let angle = 0;
  const kp = det.keypoints || [];
  if (cfg.align === "rotate" && kp.length >= 2) {
    let e = [{ x: kp[0].x * W, y: kp[0].y * H }, { x: kp[1].x * W, y: kp[1].y * H }].sort((a, c) => a.x - c.x);
    const a = Math.atan2(e[1].y - e[0].y, e[1].x - e[0].x); if (Math.abs(a) < Math.PI / 4) angle = a;
  }
  crop.width = crop.height = size;
  cctx.setTransform(1, 0, 0, 1, 0, 0); cctx.fillStyle = "#000"; cctx.fillRect(0, 0, size, size);
  cctx.imageSmoothingQuality = "high";
  cctx.translate(size / 2, size / 2); cctx.rotate(-angle); cctx.scale(size / side, size / side); cctx.translate(-cx, -cy);
  cctx.drawImage(source, 0, 0, W, H);
  const px = cctx.getImageData(0, 0, size, size).data, n = size * size, data = new Float32Array(3 * n);
  const m = cfg.mean, s = cfg.std;
  for (let j = 0; j < n; j++) for (let c = 0; c < 3; c++) data[c * n + j] = (px[j * 4 + c] / 255 - m[c]) / s[c];
  return new ort.Tensor("float32", data, [1, 3, size, size]);
}
async function classify(source,det,W,H){
  const activeSession=session,config=cfg;
  const feeds={};
  for(const {name,size} of config.inputs)feeds[name]=cropTensor(source,det,size,W,H,config);
  try{
    const out=await activeSession.run(feeds),p=Array.from(out[config.output||"probs"].data);
    Object.values(out).forEach(t=>t.dispose?.());
    if(p.length!==N||!p.every(v=>Number.isFinite(v)&&v>=0))throw new Error("Invalid seven-class output");
    return p;
  }finally{Object.values(feeds).forEach(t=>t.dispose?.())}
}

// ---------------------------------------------------------------- rendering
function renderResult(r) {
  current = r;
  if (!r || r.k < 0) {
    $("head").textContent = running ? "未检测到人脸" : $("head").textContent; $("sub").textContent = "请正对镜头，保持光线充足";
    $("dot").textContent = "🙂"; $("dot").style.background = ""; $("conf").textContent = ""; $("chip").hidden = true; setRing(null);
    lastShown = -1; for (let i = 0; i < N; i++) setBar(i, 0, false); renderMotion(r, null); return;
  }
  const unc = r.state === "uncertain", top = argmax(r.p);
  $("head").textContent = headline(r);
  $("sub").textContent = `${ZH[r.k]} · ${CLASSES[r.k]}` + (top !== r.k ? `  ｜ 最高 ${ZH[top]} ${Math.round(r.p[top] * 100)}%` : "");
  $("dot").textContent = unc ? "…" : EMOJI[r.k]; $("dot").style.background = unc ? "" : COLORS[r.k] + "44";
  if (r.k !== lastShown) { const d = $("dot"); d.classList.remove("pop"); void d.offsetWidth; d.classList.add("pop"); lastShown = r.k; }
  $("conf").textContent = Math.round(r.p[r.k] * 100) + "%"; $("conf").style.color = unc ? css("--muted") : COLORS[r.k];
  setRing(unc ? null : r.p[r.k], COLORS[r.k]);
  const micro = settings.motion && isMicro(r.k, r.state, r.m);
  const chip = micro ? "微动" : { changing: "变化中", weak: "表情较弱", uncertain: "得分低" }[r.state];
  $("chip").classList.toggle("micro", !!micro);
  $("chip").hidden = !chip; $("chip").textContent = chip || "";
  for (let i = 0; i < N; i++) setBar(i, r.p[i], i === r.k && !unc);
  renderMotion(r, r.m);
}
/** 4.0: 眉/眼/鼻颊/嘴 bars, the rule-based 判断依据 line (reference only) and the 12-region face map. */
function renderMotion(r, m) {
  $("motionCard").hidden = !settings.motion; $("mapCard").hidden = !settings.motion;
  if (!settings.motion) return;
  const ready = m && m.ready;
  for (let g = 0; g < 4; g++) $("mb-" + g).style.width = ((ready ? m.groups[g] : 0) * 100).toFixed(1) + "%";
  $("mbasis").textContent = r && r.photo ? "运动解释（实验）：照片只有一帧，没有运动信息"
    : !r || r.k < 0 ? (running ? "运动解释（实验）：未检测到人脸" : "运动解释（实验）：开始识别后显示眉、眼、鼻颊、嘴的局部运动") : explain(r.k, r.state, m);
  lastMotion = ready ? m : null; drawMotionMap();
}
function drawMotionMap() {
  const c = $("motionMap"); if (!c || c.offsetParent === null) return;
  const dpr = devicePixelRatio || 1, W = c.clientWidth, H = 190; c.width = W * dpr; c.height = H * dpr;
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const side = Math.min(W, H) - 8, s = side / PATCH, ox = (W - side) / 2, oy = (H - side) / 2, acc = css("--accent");
  g.strokeStyle = css("--line"); g.lineWidth = 2; g.beginPath(); g.ellipse(ox + 32 * s, oy + 33 * s, 27 * s, 31 * s, 0, 0, 2 * Math.PI); g.stroke();
  REGIONS.forEach(([, , x0, y0, x1, y1], i) => {   // one dot per region: size and colour follow its motion score
    const v = lastMotion ? lastMotion.regions[i] : 0, r = s * (2.2 + 2.6 * v);
    g.globalAlpha = 0.18 + 0.82 * v; g.fillStyle = acc; g.beginPath(); g.arc(ox + (x0 + x1) / 2 * s, oy + (y0 + y1) / 2 * s, r, 0, 2 * Math.PI); g.fill();
  });
  g.globalAlpha = 1;
  const top = lastMotion ? [...lastMotion.regions.keys()].sort((a, b) => lastMotion.regions[b] - lastMotion.regions[a]).filter((i) => lastMotion.regions[i] >= 0.05).slice(0, 3) : [];
  $("mapTop").textContent = !lastMotion ? "等待连续画面…" : top.length ? "运动最多：" + top.map((i) => `${REGION_ZH[i]} ${Math.round(lastMotion.regions[i] * 100)}%`).join(" · ") : "各区域无明显运动";
}
let lastShown = -1;
function setRing(v, color) {
  const ring = $("ring"); ring.classList.toggle("empty", v == null);
  ring.style.setProperty("--v", v == null ? 0 : (v * 100).toFixed(1)); if (color) ring.style.setProperty("--c", color);
}
function setStartLabel(text) { $("startBtn").querySelector("span").textContent = text; }
function setBar(i, v, on) {
  const li = $("row-" + i); li.classList.toggle("top", on);
  li.querySelector(".bar > span").style.width = (v * 100).toFixed(1) + "%"; li.querySelector(".pct").textContent = Math.round(v * 100) + "%";
}
function drawOverlay(faces, W, H, mode) {
  lastView = { faces, W, H };
  const dpr = devicePixelRatio || 1, cw = stage.clientWidth, ch = stage.clientHeight;
  overlay.width = cw * dpr; overlay.height = ch * dpr; octx.setTransform(dpr, 0, 0, dpr, 0, 0); octx.clearRect(0, 0, cw, ch);
  const sc = mode === "cover" ? Math.max(cw / W, ch / H) : Math.min(cw / W, ch / H), dx = (cw - W * sc) / 2, dy = (ch - H * sc) / 2;
  const mirror = stage.classList.contains("mirror") && mode === "cover";
  for (const { det, r } of faces) {
    const b = det.boundingBox; let x = b.originX;
    if (mirror) x = W - b.originX - b.width;
    const X = dx + x * sc, Y = dy + b.originY * sc, w = b.width * sc, h = b.height * sc;
    const col = r.state === "uncertain" ? "#ffffff" : COLORS[r.k];
    octx.lineWidth = 1.8; octx.strokeStyle = col; octx.beginPath(); octx.roundRect(X, Y, w, h, w * 0.14); octx.stroke();
    const tag = r.state === "uncertain" ? "识别中…" : `${ZH[r.k]} ${Math.round(r.p[r.k] * 100)}%`;
    octx.font = "600 11px -apple-system, 'PingFang SC', 'Microsoft YaHei', sans-serif";
    const tw = octx.measureText(tag).width, th = 19, ty = Y - th - 4 > 0 ? Y - th - 4 : Y + 4;
    octx.fillStyle = r.state === "uncertain" ? "rgba(90,94,120,.8)" : col + "d9"; octx.beginPath(); octx.roundRect(X, ty, tw + 14, th, 9.5); octx.fill();
    octx.fillStyle = "#fff"; octx.fillText(tag, X + 7, ty + 13.5);
  }
}
function drawTimeline() {
  const c = $("timeline"); if (c.offsetParent === null) return;
  const dpr = devicePixelRatio || 1, W = c.clientWidth, H = 220; c.width = W * dpr; c.height = H * dpr;
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const smp = log ? log.samples : [], end = smp.length ? smp[smp.length - 1].t : 0, start = Math.max(0, end - 90), span = Math.max(10, end - start);
  const top = 8, bottom = H - 62; g.strokeStyle = css("--line"); g.lineWidth = 1;
  [0, 0.5, 1].forEach((lv) => { const y = bottom - lv * (bottom - top); g.beginPath(); g.moveTo(0, y); g.lineTo(W, y); g.stroke(); });
  const X = (t) => ((t - start) / span) * W;
  for (const s of smp) { if (s.t < start) continue; g.fillStyle = s.p ? COLORS[s.k] : css("--line"); g.fillRect(X(s.t), bottom + 10, Math.max(2, (0.5 / span) * W), 22); }
  g.fillStyle = css("--accent"); for (const s of smp) if (s.t >= start && s.mi) { g.beginPath(); g.arc(X(s.t) + 1, bottom + 4, 2.6, 0, 2 * Math.PI); g.fill(); }
  if (!smp.length) { g.fillStyle = css("--muted"); g.font = "13px -apple-system, 'PingFang SC', 'Microsoft YaHei', sans-serif"; g.textAlign = "center";
    g.fillText("开始识别后，这里会显示最近 90 秒的变化", W / 2, (top + bottom) / 2 + 4); g.textAlign = "start"; }
  const last = [...smp].reverse().find((s) => s.p);
  if (last) {
    g.strokeStyle = COLORS[last.k]; g.lineWidth = 2.5; g.beginPath(); let open = false;
    for (const s of smp) { if (s.t < start) continue; if (!s.p) { open = false; continue; } const y = bottom - s.p[last.k] * (bottom - top); open ? g.lineTo(X(s.t), y) : g.moveTo(X(s.t), y); open = true; }
    g.stroke();
  }
  g.fillStyle = css("--muted"); g.font = "11px sans-serif"; g.fillText(`${start.toFixed(0)}s`, 0, H - 14); const et = `${end.toFixed(0)}s`; g.fillText(et, W - g.measureText(et).width, H - 14);
}
function drawRadar(target, size) {
  const c = target || $("radar"); if (!target && c.offsetParent === null) return;
  const dpr = target ? 1 : devicePixelRatio || 1, W = size || c.clientWidth, H = size || 260;
  if (!target) { c.width = W * dpr; c.height = H * dpr; }
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); if (!target) g.clearRect(0, 0, W, H);
  const s = log ? log.summary() : null, means = s ? s.means : new Array(N).fill(0);
  const cx = W / 2, cy = H / 2, R = Math.min(W, H) / 2 - 30, pt = (i, r) => [cx + r * Math.cos((i * 2 * Math.PI) / N - Math.PI / 2), cy + r * Math.sin((i * 2 * Math.PI) / N - Math.PI / 2)];
  g.strokeStyle = target ? "#e3e5f0" : css("--line"); g.lineWidth = 1;
  [0.25, 0.5, 0.75, 1].forEach((lv) => { g.beginPath(); for (let i = 0; i <= N; i++) { const [x, y] = pt(i % N, R * lv); i ? g.lineTo(x, y) : g.moveTo(x, y); } g.stroke(); });
  g.fillStyle = target ? "#7f86a0" : css("--muted"); g.font = `${Math.max(11, R / 9)}px sans-serif`; g.textAlign = "center";
  for (let i = 0; i < N; i++) { const [x, y] = pt(i, R); g.beginPath(); g.moveTo(cx, cy); g.lineTo(x, y); g.stroke(); const [tx, ty] = pt(i, R + 16); g.fillText(ZH[i], tx, ty + 4); }
  g.beginPath(); for (let i = 0; i <= N; i++) { const [x, y] = pt(i % N, R * Math.max(0.015, means[i % N])); i ? g.lineTo(x, y) : g.moveTo(x, y); }
  g.fillStyle = "rgba(99,102,217,.3)"; g.fill(); g.strokeStyle = target ? "#6366d9" : css("--accent"); g.lineWidth = 2.5; g.stroke(); g.textAlign = "start";
  if (!target) {
    $("metrics").textContent = s && s.n ? `有效采样 ${s.n} · 时长 ${s.duration.toFixed(0)} 秒 · 平均得分 ${Math.round(s.conf * 100)}%\n预测稳定度 ${s.stability != null ? Math.round(s.stability * 100) + "%" : "样本不足"} · 标签切换 ${s.flipsPerMin != null ? s.flipsPerMin.toFixed(1) + " 次/分" : "样本不足"}\n${topShares(s)}\n\n${log.narrative()}`       : "暂无记录 · 开始识别或选择一张照片后，这里会生成本次的七维情绪画像与小结。";
  }
}

function topShares(s) {
  return "表情占比 " + [...s.shares.keys()].sort((a, b) => s.shares[b] - s.shares[a]).slice(0, 3).filter((i) => s.shares[i] > 0)
    .map((i) => `${ZH[i]} ${Math.round(s.shares[i] * 100)}%`).join(" · ");
}

// ---------------------------------------------------------------- camera loop
async function startCamera() {
  epoch++;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  try { stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false }); }
  catch (e) {
    status(e && e.name === "NotAllowedError" ? "相机权限未开启：请在浏览器地址栏的网站设置中允许使用相机，或选择照片识别" : "无法打开摄像头：" + e.message);
    $("head").textContent = "需要相机权限"; $("sub").textContent = "画面只在本机处理，不会上传"; return; }
  video.srcObject = stream; await video.play(); video.hidden = false; still.hidden = true;
  $("placeholder").style.display = "none"; stage.classList.toggle("mirror", facing === "user");
  $("switchBtn").disabled = false; setStartLabel("停止"); $("startBtn").className = "stop";
  stabs.forEach((s) => s.reset()); motion.reset(); log = new SessionLog("camera"); $("fps").hidden = false; $("timer").hidden = false;
  video.style.opacity = 0; requestAnimationFrame(() => (video.style.opacity = 1)); keepAwake(true);
  status(settings.eco ? "识别中 · 省电" : "识别中");
  if (!running) { running = true; requestAnimationFrame(loop); }
}
function stopCamera() {
  const was = running; running = false; epoch++;
  if (stream) stream.getTracks().forEach((t) => t.stop()); stream = null;
  setStartLabel("开启摄像头"); $("startBtn").className = "primary"; $("switchBtn").disabled = true; $("fps").hidden = true; $("timer").hidden = true; keepAwake(false);
  if (was) { saveHistory(); status("已停止"); }
}
async function loop() {
  if (!running) return;
  const now = performance.now();
  if (!busy && video.readyState >= 2 && now - lastRun >= 1000 / (settings.eco ? Math.min(settings.fps, ECO_FPS) : settings.fps)) {
    busy = true; lastRun = now; const token=epoch;
    try {
      const W = video.videoWidth, H = video.videoHeight, t0 = performance.now();
      let dets = detector.detect(video).detections.sort((a, b) => b.boundingBox.width * b.boundingBox.height - a.boundingBox.width * a.boundingBox.height).slice(0, settings.multi ? 3 : 1);
      if (dets.length > 1 && lastFaces.length) {
        const ctr = (d) => [d.boundingBox.originX + d.boundingBox.width / 2, d.boundingBox.originY + d.boundingBox.height / 2];
        dets.sort((a, b) => Math.min(...lastFaces.map((c) => Math.hypot(ctr(a)[0] - c[0], ctr(a)[1] - c[1]))) - Math.min(...lastFaces.map((c) => Math.hypot(ctr(b)[0] - c[0], ctr(b)[1] - c[1]))));
      }
      const faces = [];
      for (let i = 0; i < dets.length; i++) faces.push({ det: dets[i], r: stabs[i].update(await classify(video, dets[i], W, H)) });
      if(token!==epoch || !running)return;
      for (let i = dets.length; i < 3; i++) stabs[i].update(null);
      lastFaces = dets.map((d) => [d.boundingBox.originX + d.boundingBox.width / 2, d.boundingBox.originY + d.boundingBox.height / 2]);
      const main = faces[0] ? faces[0].r : null;
      if (settings.motion && dets.length) {
        const tm = performance.now(), kp = dets[0].keypoints || [], b = dets[0].boundingBox;
        const eyes = kp.length >= 2 ? [[kp[0].x * W, kp[0].y * H], [kp[1].x * W, kp[1].y * H]] : eyesFromBox(b.originX, b.originY, b.width, b.height);
        let gray = samplePatch(video, eyes[0], eyes[1]);
        if (gray && stage.classList.contains("mirror")) gray = mirrorPatch(gray);   // 左/右 as shown on screen
        main.m = motion.update(gray, now / 1000); motionMs = performance.now() - tm;
      } else { motion.reset(); if (main) main.m = null; motionMs = 0; }
      drawOverlay(faces, W, H, "cover"); renderResult(main);
      if (log.add(main ? main.p : null, main ? main.k : -1, false, main && main.m, main && isMicro(main.k, main.state, main.m))) { drawTimeline(); drawRadar(); }
      const t = performance.now(); fps = lastT ? 0.9 * fps + 0.1 * (1000 / (t - lastT)) : 0; lastT = t;
      $("fps").textContent = `${fps.toFixed(0)} fps · ${(t - t0).toFixed(0)} ms`;
      $("meta").textContent = `${dets.length} 张人脸 · ${ort.env.wasm.numThreads} 线程 · 标签切换 ${stabs[0].switches} 次` + (settings.motion && dets.length ? ` · 运动解释 ${motionMs.toFixed(1)} ms` : "");
    } catch (e) { console.error(e); }
    finally { busy=false; }
  }
  requestAnimationFrame(loop);
}
function mirrorPatch(g) { const o = new Float64Array(g.length); for (let y = 0; y < PATCH; y++) for (let x = 0; x < PATCH; x++) o[y * PATCH + x] = g[y * PATCH + PATCH - 1 - x]; return o; }
async function runOnImage(file) {
  stopCamera(); const token=epoch;
  still.src = URL.createObjectURL(file); await still.decode(); still.hidden = false; video.hidden = true;
  stage.classList.remove("mirror"); $("placeholder").style.display = "none";
  const W = still.naturalWidth, H = still.naturalHeight;
  const dets = detector.detect(still).detections.sort((a, b) => b.boundingBox.width * b.boundingBox.height - a.boundingBox.width * a.boundingBox.height).slice(0, settings.multi ? 3 : 1);
  log = new SessionLog("photo");
  if (!dets.length) { drawOverlay([], W, H, "contain"); renderResult(null); $("head").textContent = "未检测到人脸"; status("这张图片里没有检测到人脸"); return; }
  const faces = [];
  for (const d of dets) faces.push({ det: d, r: newStab().single(await classify(still, d, W, H)) });
  if(token!==epoch)return;
  faces[0].r.photo = true; motion.reset();
  drawOverlay(faces, W, H, "contain"); renderResult(faces[0].r); log.add(faces[0].r.p, faces[0].r.k, true);
  drawTimeline(); drawRadar(); saveHistory(); status(`识别完成 · ${dets.length} 张人脸`);
}

// ---------------------------------------------------------------- exports, history, settings
function snapshot() {
  const src = !video.hidden && running ? video : !still.hidden ? still : null;
  if (!src) { status("暂无画面"); return; }
  const W = src.videoWidth || src.naturalWidth, H = src.videoHeight || src.naturalHeight, out = document.createElement("canvas");
  out.width = W; out.height = H + 140; const g = out.getContext("2d");
  g.fillStyle = "#f4f5fb"; g.fillRect(0, 0, out.width, out.height);
  if (stage.classList.contains("mirror")) { g.save(); g.translate(W, 0); g.scale(-1, 1); g.drawImage(src, 0, 0, W, H); g.restore(); } else g.drawImage(src, 0, 0, W, H);
  const mirror = stage.classList.contains("mirror");
  for (const { det, r: fr } of lastView.faces) {
    const b = det.boundingBox, x = mirror ? W - b.originX - b.width : b.originX, col = fr.state === "uncertain" ? "#ffffff" : COLORS[fr.k];
    g.lineWidth = Math.max(2, W / 400); g.strokeStyle = col; g.beginPath(); g.roundRect(x, b.originY, b.width, b.height, b.width * 0.14); g.stroke();
    const tag = fr.state === "uncertain" ? "识别中…" : `${ZH[fr.k]} ${Math.round(fr.p[fr.k] * 100)}%`, fs = Math.max(14, W / 60);
    g.font = `600 ${fs}px sans-serif`; const tw = g.measureText(tag).width, th = fs * 1.7, ty = Math.max(0, b.originY - th - 4);
    g.fillStyle = fr.state === "uncertain" ? "rgba(90,94,120,.8)" : col + "d9"; g.beginPath(); g.roundRect(x, ty, tw + fs, th, th / 2); g.fill();
    g.fillStyle = "#fff"; g.fillText(tag, x + fs / 2, ty + th * 0.7);
  }
  const r = current; g.fillStyle = "#262b45"; g.font = "bold 34px sans-serif"; g.fillText(headline(r), 30, H + 58);
  if (r && r.k >= 0) { g.fillStyle = "#7f86a0"; g.font = "18px sans-serif"; g.fillText(`${ZH[r.k]} ${Math.round(r.p[r.k] * 100)}% · ${CLASSES[r.k]}`, 30, H + 96); }
  const mark = "灵犀 EmoNexus · " + new Date().toLocaleString("zh-CN", { hour12: false }); g.font = "16px sans-serif";
  const tw = g.measureText(mark).width; g.fillStyle = "rgba(20,22,40,.5)"; g.beginPath(); g.roundRect(W - tw - 36, H - 42, tw + 24, 30, 12); g.fill();
  g.fillStyle = "#fff"; g.fillText(mark, W - tw - 24, H - 21);
  const a = document.createElement("a"); a.download = "EmoNexus-" + Date.now() + ".png"; a.href = out.toDataURL("image/png"); a.click();
  status("截图已下载（带水印）");
}
let templatePromise=fetch("report.html").then(r=>{if(!r.ok)throw new Error("报告模板未就绪");return r.text()});
function payload(){return {version:"4.0",motion_summary:log.motionSummary(),region_keys:KEYS,classes:CLASSES,started:log.started.toISOString(),mode:log.mode,model:cfg.name,title:log.title,markers:log.markers,timeline:log.samples,summary:log.summary()}}
async function reportHtml(data=payload()){return (await templatePromise).replace("__PAYLOAD__",JSON.stringify(data).replace(/<\//g,"<\\/"))}
async function openReport(){
  if(running)stopCamera();if(!log?.summary().n){status("暂无记录");return}
  const w=window.open("about:blank","_blank");
  try{const html=await reportHtml(),url=URL.createObjectURL(new Blob([html],{type:"text/html"}));
    if(w)w.location.href=url;const a=document.createElement("a");a.href=url;a.download="EmoNexus-report-"+Date.now()+".html";a.click();status("观察手记已导出")
  }catch(e){w?.close();status(e.message)}
}
function historyDB(){return new Promise((resolve,reject)=>{let q=indexedDB.open("EmoNexusStudio",1);q.onupgradeneeded=()=>q.result.createObjectStore("sessions",{keyPath:"started"});q.onsuccess=()=>resolve(q.result);q.onerror=()=>reject(q.error)})}
async function saveHistory(){
  if(!log?.summary().n)return;
  try{let db=await historyDB(),tx=db.transaction("sessions","readwrite");tx.objectStore("sessions").put(payload());tx.oncomplete=()=>db.close();tx.onerror=()=>{db.close();status("记录保存失败")}}
  catch(e){status("记录保存失败")}
}
$("historyBtn").onclick=async()=>{
  const db=await historyDB(),q=db.transaction("sessions").objectStore("sessions").getAll();
  q.onsuccess=()=>{db.close();const h=q.result.sort((a,b)=>b.started.localeCompare(a.started));
    $("historyList").replaceChildren();
    if(!h.length){$("historyList").innerHTML='<li class="empty"><div class="ph-icon"><svg><use href="#i-history"/></svg></div>还没有记录<br><small>停止识别或识别一张照片后，会自动保存统计摘要</small></li>'}
    h.forEach(x=>{const li=document.createElement("li"),button=document.createElement("button");
      const s=x.summary||{},m=s.means||[],k=m.length?m.indexOf(Math.max(...m)):-1;
      const dot=document.createElement("span");dot.className="h-dot";dot.textContent=k>=0?EMOJI[k]:"🙂";if(k>=0)dot.style.background=COLORS[k]+"33";
      const t=document.createElement("span");t.className="h-t";const b=document.createElement("b");b.textContent=x.title||"观察手记";
      const sm=document.createElement("small");sm.textContent=new Date(x.started).toLocaleString("zh-CN",{hour12:false})+" · "+(x.mode==="photo"?"照片":`${Math.round(s.duration||0)} 秒`)+(k>=0?" · 主要 "+ZH[k]:"");
      t.append(b,sm);const go=document.createElement("span");go.className="h-go";go.textContent="›";button.append(dot,t,go);
      button.onclick=async()=>{const w=window.open("about:blank");const html=await reportHtml(x);if(w)w.location.href=URL.createObjectURL(new Blob([html],{type:"text/html"}))};li.appendChild(button);$("historyList").appendChild(li)});
    $("history").showModal();
  }
};
$("clearHistory").onclick = async () => {let db=await historyDB();let tx=db.transaction("sessions","readwrite");tx.objectStore("sessions").clear();tx.oncomplete=()=>{db.close();status("历史记录已清空")}};
$("settingsBtn").onclick = () => { $("setFps").value = settings.fps; $("setSmooth").value = settings.smooth; $("setMulti").checked = settings.multi;
  $("setEco").checked = !!settings.eco; $("setAwake").checked = settings.awake !== false; $("setMotion").checked = settings.motion !== false; $("settings").showModal(); };
$("settings").addEventListener("close", () => {
  settings = { fps: +$("setFps").value, smooth: +$("setSmooth").value, multi: $("setMulti").checked, eco: $("setEco").checked, awake: $("setAwake").checked, motion: $("setMotion").checked };
  saveSettings(); paintEco(); keepAwake(running); stabs = [newStab(), newStab(), newStab()]; motion.reset(); renderMotion(current, null); status("设置已保存");
});
// Same model either way: 省电 only lowers how often it runs, so switching never reloads anything.
document.querySelectorAll("#presetSeg button").forEach((b) => (b.onclick = () => {
  settings.eco = b.dataset.p === "eco"; saveSettings(); paintEco();
  status(settings.eco ? `已开启省电 · 同一模型，每秒最多识别 ${ECO_FPS} 次` : `极速 · 每秒最多识别 ${settings.fps} 次`);
}));
function exportCsv() {
  if (!log?.summary().n) { status("暂无记录"); return; }
  const hasM = log.samples.some((x) => x.m);   // 4.0: optional motion columns
  const rows = ["seconds,label," + CLASSES.join(",") + (hasM ? "," + KEYS.map((k) => "motion_" + k).join(",") + ",head_motion,micro" : "")].concat(log.samples.map((x) => x.t.toFixed(2) + "," + (x.p ? CLASSES[x.k] : "") + "," + (x.p ? x.p.map((v) => v.toFixed(5)).join(",") : ",".repeat(N - 1))
    + (hasM ? "," + (x.m ? x.m.map((v) => v.toFixed(3)).join(",") + "," + x.h + "," + x.mi : ",".repeat(13)) : "")));
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob(["\ufeff" + rows.join("\r\n")], { type: "text/csv" }));
  a.download = "EmoNexus-timeline-" + Date.now() + ".csv"; a.click(); status("时间轴 CSV 已导出");
}
$("csvBtn").onclick = exportCsv;
$("startBtn").onclick = () => (running ? stopCamera() : startCamera());
$("switchBtn").onclick = () => { facing = facing === "user" ? "environment" : "user"; startCamera(); };
$("fileInput").onchange = (e) => e.target.files[0] && runOnImage(e.target.files[0]);
$("shotBtn").onclick = snapshot;
$("reportBtn").onclick = openReport;
addEventListener("resize", () => { drawTimeline(); drawRadar(); drawMotionMap(); });
// 4.0 keyboard shortcuts: Space start/stop, M mark, S snapshot (ignored while typing or in a dialog)
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || document.querySelector("dialog[open]")) return;
  if (e.code === "Space" && !$("startBtn").disabled) { e.preventDefault(); running ? stopCamera() : startCamera(); }
  else if (e.key === "m" || e.key === "M") $("markBtn").click();
  else if (e.key === "s" || e.key === "S") snapshot();
});
renderMotion(null, null);
init();
// Automated UI tests only (?test): drive the real renderer with the shared synthetic motion sequences.
if (new URLSearchParams(location.search).has("test")) window.EmxTest = { MotionExplainer, syntheticPatch, isMicro, renderResult, drawTimeline,
  newLog: () => (log = new SessionLog("camera")), add: (r) => log.add(r.p, r.k, true, r.m, isMicro(r.k, r.state, r.m)), payload: () => payload() };

$("markBtn").onclick=()=>{if(!log?.samples.length)return;log.markers.push({t:log.samples.at(-1).t,label:"关键时刻"});status("已标记 · "+log.markers.length)};
setInterval(()=>{if(!running||!log)return;let n=+$("sessionMode").value,el=(performance.now()-log.t0)/1000;
  $("timer").textContent=n?`剩余 ${Math.max(0,Math.ceil(n-el))}s`:`${Math.floor(el/60)}:${String(Math.floor(el%60)).padStart(2,"0")}`;
  if(n&&el>=n){stopCamera();status("观察完成")}},500);
document.addEventListener("visibilitychange",()=>{if(document.hidden&&running)stopCamera()});
