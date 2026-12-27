// 灵犀 EmoNexus 4.0 · 运动解释层（实验）. Same algorithm as apps/windows/motion_layer.py and Android MotionExplainer.kt,
// checked against apps/shared/motion-fixtures.json. Inspired by M2E (arXiv:2612.39371) but NOT its trained SVM: no learned
// model, no micro-expression classifier. Measures compensated local face motion over ~0.5 s in 12 FACS-style regions.
export const P = 64, CELL = 4, GRID = P / CELL, EYE_L = [20, 24], EYE_R = [44, 24];
export const WINDOW_S = 0.5, MAX_GAP_S = 0.6, NOISE = 0.12, SAT = 1.2, MOVE = 0.25, HEAD_MAX = 6.0, TEX = 4.0, CLAMP = 3.0;
export const REGIONS = [
  ["brow_l", "左眉", 6, 8, 30, 19], ["brow_r", "右眉", 34, 8, 58, 19],
  ["eye_l", "左眼", 8, 19, 30, 29], ["eye_r", "右眼", 34, 19, 56, 29],
  ["nose", "鼻", 24, 27, 40, 42], ["cheek_l", "左颊", 4, 29, 23, 44], ["cheek_r", "右颊", 41, 29, 60, 44],
  ["mouth_l", "左嘴角", 10, 41, 25, 55], ["mouth_r", "右嘴角", 39, 41, 54, 55],
  ["lip_u", "上唇", 25, 39, 39, 46], ["lip_d", "下唇", 25, 46, 39, 54], ["chin", "下巴", 18, 54, 46, 63],
];
export const KEYS = REGIONS.map((r) => r[0]), REGION_ZH = REGIONS.map((r) => r[1]);
export const GROUPS = [["眉", [0, 1]], ["眼", [2, 3]], ["鼻颊", [4, 5, 6]], ["嘴", [7, 8, 9, 10, 11]]];
export const GROUP_ZH = GROUPS.map((g) => g[0]);
const EXPECT = [[0, 1, 3], [2, 3], [0, 1, 3], [3, 2, 1], [0, 3], [0, 1, 3], []];
const PHRASE = ["皱眉、眼睑收紧或抿嘴", "皱鼻、上唇上提", "抬眉聚眉、睁眼或嘴角横拉", "嘴角上扬、脸颊上提", "眉内侧上扬、嘴角下拉", "抬眉、睁眼、张嘴", ""];
const CLASS_ZH = ["生气", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静"];
const LO = [], HI = [], CENTER = [];
for (let i = 0; i < GRID; i++) { LO.push(Math.max(1, i * CELL - 1)); HI.push(Math.min(P - 1, i * CELL + CELL + 1)); CENTER.push(i * CELL + CELL / 2); }
const MASKS = REGIONS.map(([, , x0, y0, x1, y1]) => {
  const cells = [];
  for (let j = 0; j < GRID; j++) for (let i = 0; i < GRID; i++)
    if (CENTER[j] >= y0 && CENTER[j] < y1 && CENTER[i] >= x0 && CENTER[i] < x1) cells.push(j * GRID + i);
  return cells;
});

export function eyesFromBox(x, y, w, h) { return [[x + 0.31 * w, y + 0.38 * h], [x + 0.69 * w, y + 0.38 * h]]; }

/** Canvas transform (a,b,c,d,e,f) drawing the image so the eyes land on EYE_L / EYE_R in a 64x64 patch, or null. */
export function patchTransform(e1, e2) {
  let [A, B] = [e1, e2].sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  const dx = B[0] - A[0], dy = B[1] - A[1], d = Math.hypot(dx, dy);
  if (!(d >= 4)) return null;
  const s = (EYE_R[0] - EYE_L[0]) / d, c = (dx / d) * s, si = (dy / d) * s;
  // patch = [[c, si], [-si, c]] * img + t
  return [c, -si, si, c, EYE_L[0] - (c * A[0] + si * A[1]), EYE_L[1] - (-si * A[0] + c * A[1])];
}

const pc = typeof document !== "undefined" ? document.createElement("canvas") : null;
const pctx = pc ? (pc.width = pc.height = P, pc.getContext("2d", { willReadFrequently: true })) : null;
/** Grey 64x64 patch (Float64Array, 0..255) from a video/image element, or null. */
export function samplePatch(source, e1, e2) {
  const m = patchTransform(e1, e2); if (!m || !pctx) return null;
  pctx.setTransform(1, 0, 0, 1, 0, 0); pctx.fillStyle = "#808080"; pctx.fillRect(0, 0, P, P);
  pctx.imageSmoothingEnabled = true; pctx.imageSmoothingQuality = "low";
  pctx.setTransform(...m); pctx.drawImage(source, 0, 0);
  const px = pctx.getImageData(0, 0, P, P).data, g = new Float64Array(P * P);
  for (let k = 0; k < P * P; k++) g[k] = 0.299 * px[k * 4] + 0.587 * px[k * 4 + 1] + 0.114 * px[k * 4 + 2];
  return g;
}

export function prepare(gray) {
  const h = new Float64Array(P * P), o = new Float64Array(P * P), at = (y, x) => gray[y * P + Math.min(P - 1, Math.max(0, x))];
  for (let y = 0; y < P; y++) for (let x = 0; x < P; x++) h[y * P + x] = (at(y, x - 1) + 2 * at(y, x) + at(y, x + 1)) / 4;
  const hv = (y, x) => h[Math.min(P - 1, Math.max(0, y)) * P + x];
  for (let y = 0; y < P; y++) for (let x = 0; x < P; x++) o[y * P + x] = (hv(y - 1, x) + 2 * hv(y, x) + hv(y + 1, x)) / 4;
  return o;
}

function solve4(A, b) {
  const M = A.map((r, i) => [...r, b[i]]);
  for (let i = 0; i < 4; i++) {
    let piv = i; for (let r = i + 1; r < 4; r++) if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
    if (Math.abs(M[piv][i]) < 1e-9) return null;
    [M[i], M[piv]] = [M[piv], M[i]];
    for (let r = 0; r < 4; r++) if (r !== i) { const f = M[r][i] / M[i][i]; for (let c = i; c < 5; c++) M[r][c] -= f * M[i][c]; }
  }
  return M.map((r, i) => r[4] / M[i][i]);
}
function fit(u, v, w) {
  let sw = 0, nz = 0, sxx = 0, sx = 0, sy = 0, b0 = 0, b1 = 0, su = 0, sv = 0;
  for (let k = 0; k < GRID * GRID; k++) {
    const wk = w[k]; if (!(wk > 0)) continue;
    const x = CENTER[k % GRID] - P / 2, y = CENTER[(k / GRID) | 0] - P / 2;
    sw += wk; nz++; sxx += wk * (x * x + y * y); sx += wk * x; sy += wk * y;
    b0 += wk * (x * u[k] + y * v[k]); b1 += wk * (-y * u[k] + x * v[k]); su += wk * u[k]; sv += wk * v[k];
  }
  if (sw <= 0) return [0, 0, 0, 0];
  if (nz >= 8) { const p = solve4([[sxx, 0, sx, sy], [0, sxx, -sy, sx], [sx, -sy, sw, 0], [sy, sx, 0, sw]], [b0, b1, su, sv]); if (p) return p; }
  return [0, 0, su / sw, sv / sw];
}

/** Prepared patches a (earlier) and b (later) -> {regions: 12 residuals, head}. */
export function pairMotion(a, b) {
  const n = P * P, gx = new Float64Array(n), gy = new Float64Array(n), gt = new Float64Array(n);
  let ma = 0, mb = 0; for (let k = 0; k < n; k++) { ma += a[k]; mb += b[k]; } ma /= n; mb /= n;
  for (let y = 0; y < P; y++) for (let x = 0; x < P; x++) {
    const k = y * P + x;
    if (x > 0 && x < P - 1) gx[k] = (b[k + 1] - b[k - 1] + a[k + 1] - a[k - 1]) * 0.25;
    if (y > 0 && y < P - 1) gy[k] = (b[k + P] - b[k - P] + a[k + P] - a[k - P]) * 0.25;
    gt[k] = (b[k] - mb) - (a[k] - ma);
  }
  const C = GRID * GRID, u = new Float64Array(C), v = new Float64Array(C), w = new Float64Array(C);
  for (let j = 0; j < GRID; j++) for (let i = 0; i < GRID; i++) {
    let sxx = 0, sxy = 0, syy = 0, sxt = 0, syt = 0;
    for (let y = LO[j]; y < HI[j]; y++) for (let x = LO[i]; x < HI[i]; x++) {
      const k = y * P + x, X = gx[k], Y = gy[k], T = gt[k];
      sxx += X * X; sxy += X * Y; syy += Y * Y; sxt += X * T; syt += Y * T;
    }
    const cnt = (HI[j] - LO[j]) * (HI[i] - LO[i]); sxx /= cnt; sxy /= cnt; syy /= cnt; sxt /= cnt; syt /= cnt;
    const tr = sxx + syy; if (tr < TEX) continue;
    const det = sxx * syy - sxy * sxy, lam = tr / 2 - Math.sqrt(Math.max(0, (sxx - syy) ** 2 / 4 + sxy * sxy));
    let uu, vv, ww;
    if (lam > 0.05 * tr && det > 1e-9) { uu = (-syy * sxt + sxy * syt) / det; vv = (sxy * sxt - sxx * syt) / det; ww = 1; }
    else { uu = -sxt / tr; vv = -syt / tr; ww = 0.5; }
    const c = j * GRID + i; u[c] = Math.min(CLAMP, Math.max(-CLAMP, uu)); v[c] = Math.min(CLAMP, Math.max(-CLAMP, vv)); w[c] = ww;
  }
  const residual = (p) => {
    const r = new Float64Array(C);
    for (let k = 0; k < C; k++) { const x = CENTER[k % GRID] - P / 2, y = CENTER[(k / GRID) | 0] - P / 2;
      r[k] = Math.hypot(u[k] - (p[0] * x - p[1] * y + p[2]), v[k] - (p[1] * x + p[0] * y + p[3])); }
    return r;
  };
  let p = fit(u, v, w), res = residual(p);
  const valid = []; for (let k = 0; k < C; k++) if (w[k] > 0) valid.push(res[k]);
  if (valid.length) {
    valid.sort((x, y) => x - y);
    const thr = Math.max(0.25, 2.5 * valid[(valid.length - 1) >> 1]), w2 = new Float64Array(C);
    for (let k = 0; k < C; k++) w2[k] = res[k] <= thr ? w[k] : 0;
    p = fit(u, v, w2); res = residual(p);
  }
  const regions = MASKS.map((cells) => cells.reduce((s, k) => s + (w[k] > 0 ? Math.max(0, res[k] - NOISE) : 0), 0) / cells.length);
  return { regions, head: Math.hypot(p[2], p[3]) + 20 * Math.hypot(p[0], p[1]) };
}

export class MotionExplainer {
  constructor() { this.reset(); }
  reset() { this.prev = null; this.prevT = null; this.entries = []; this.lastCostMs = 0; }
  update(gray, t) {
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (!gray) { this.reset(); return this.result(); }
    const cur = prepare(gray);
    if (this.prev && t - this.prevT > 0 && t - this.prevT <= MAX_GAP_S) { const m = pairMotion(this.prev, cur); this.entries.push([t, m.regions, m.head]); }
    else if (this.prev) this.entries = [];
    this.prev = cur; this.prevT = t;
    this.entries = this.entries.filter((e) => e[0] > t - WINDOW_S - 1e-6);
    this.lastCostMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
    return this.result();
  }
  result() {
    const sums = new Array(12).fill(0); let head = 0;
    for (const [, r, h] of this.entries) { for (let i = 0; i < 12; i++) sums[i] += r[i]; head += h; }
    const regions = sums.map((s) => Math.min(1, s / SAT)), groups = GROUPS.map(([, idx]) => Math.max(...idx.map((i) => regions[i])));
    return { ready: this.entries.length > 0, regions, groups, head, headLarge: head > HEAD_MAX };
  }
}

export const isMicro = (k, state, m) => !!(m && m.ready && !m.headLarge && k === 6 && state !== "uncertain" && Math.max(...m.regions) >= MOVE);

export function explain(k, state, m) {
  if (!m || !m.ready) return "运动解释（实验）：等待连续画面…";
  if (m.headLarge) return "判断依据（参考）：头部移动较大，局部运动暂不解释";
  if (k < 0 || state === "uncertain") return "判断依据（参考）：模型得分偏低，暂不解释";
  const moved = [0, 1, 2, 3].filter((g) => m.groups[g] >= MOVE), names = (gs) => gs.map((g) => GROUP_ZH[g]).join("、");
  if (k === 6) return moved.length ? `微动（实验）：${names(moved)} 有细微运动，模型仍判为平静` : "判断依据（参考）：平静，面部各区域无明显运动";
  if (!moved.length) return `判断依据（参考）：「${CLASS_ZH[k]}」来自静态外观，当前无明显局部运动`;
  const matched = EXPECT[k].filter((g) => moved.includes(g));
  return matched.length ? `判断依据（参考）：「${CLASS_ZH[k]}」＋ ${names(matched)} 区域运动，符合常见的${PHRASE[k]}`
    : `判断依据（参考）：「${CLASS_ZH[k]}」；运动在 ${names(moved)}，与常见的${PHRASE[k]}不同，仅供参考`;
}

/** Same deterministic synthetic sequences as motion_layer.synthetic_patch (tests only). */
export function syntheticPatch(kind, f) {
  const g = new Float64Array(P * P);
  for (let yy = 0; yy < P; yy++) for (let xx = 0; xx < P; xx++) {
    let X = xx, Y = yy;
    if (kind === "head") {
      const a = 0.012 * f, s = 1 + 0.006 * f, dx = X - 32, dy = Y - 32;
      X = 32 + (Math.cos(a) * dx + Math.sin(a) * dy) / s - 0.7 * f; Y = 32 + (-Math.sin(a) * dx + Math.cos(a) * dy) / s - 0.45 * f;
    } else if (kind === "mouth" || kind === "brow" || kind === "subtle") {
      const [cx, cy] = kind === "brow" ? [18, 14] : [32, 50], amp = kind === "subtle" ? 0.35 : 1;
      const e = Math.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * 25));
      const nx = X - 0.55 * amp * f * e, ny = Y + (kind === "brow" ? -0.45 : 0.35) * amp * f * e; X = nx; Y = ny;
    }
    g[yy * P + xx] = 128 + 40 * Math.sin(0.37 * X + 0.11 * Y) + 30 * Math.sin(0.23 * Y - 0.19 * X + 1) + 20 * Math.sin(0.71 * X) * Math.cos(0.53 * Y) + 12 * Math.cos(0.9 * Y + 0.3 * X);
  }
  return g;
}
