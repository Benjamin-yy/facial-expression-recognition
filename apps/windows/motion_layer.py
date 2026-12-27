"""灵犀 EmoNexus 4.0 · 运动解释层 (experimental, on-device, no learned model).

Inspired by M2E (arXiv:2612.39371): compensated facial motion pooled into 12 FACS-style regions. This is NOT the
paper's trained RBF-SVM and does not classify micro-expressions; it only measures where the face moved over the last
~0.5 s and turns that into a rule-based, clearly labelled hint next to the (unchanged) 7-class model output.

Pipeline, identical in docs/motion.js and android/.../MotionExplainer.kt (checked with apps/shared/motion-fixtures.json):
  1. each processed frame: 64x64 grey patch, similarity-aligned so the eyes land on (20,24) and (44,24)
     (eye landmarks from YuNet / ML Kit / MediaPipe; this already removes most head translation, roll and scale),
     then a [1 2 1] blur;
  2. between consecutive patches: Lucas-Kanade flow on a 16x16 grid of 4 px cells (6x6 windows, brightness-mean removed);
  3. head-motion compensation: weighted least-squares similarity (scale/rotation/translation) fit to all cell flows,
     refit after dropping outlier cells; the fitted global motion is subtracted and reported as head motion;
  4. residual magnitude minus a noise floor, averaged inside 12 regions, summed over the last 0.5 s, scaled to 0..1.
"""
import math

import numpy as np

P = 64
CELL = 4
GRID = P // CELL
EYE_L = (20.0, 24.0)
EYE_R = (44.0, 24.0)
WINDOW_S = 0.5
MAX_GAP_S = 0.6
NOISE = 0.12      # px per frame pair, removed from every cell residual
SAT = 1.2         # accumulated px over the window that maps to 1.0
MOVE = 0.25       # region / group score counted as "moved"
HEAD_MAX = 6.0    # accumulated head motion (px in the 64 px patch) above which local motion is not interpreted
TEX = 4.0         # minimum structure-tensor trace for a cell to carry flow
CLAMP = 3.0

REGIONS = [  # key, zh, x0, y0, x1, y1 (patch px, end exclusive; left/right as seen in the shown image)
    ("brow_l", "左眉", 6, 8, 30, 19), ("brow_r", "右眉", 34, 8, 58, 19),
    ("eye_l", "左眼", 8, 19, 30, 29), ("eye_r", "右眼", 34, 19, 56, 29),
    ("nose", "鼻", 24, 27, 40, 42), ("cheek_l", "左颊", 4, 29, 23, 44), ("cheek_r", "右颊", 41, 29, 60, 44),
    ("mouth_l", "左嘴角", 10, 41, 25, 55), ("mouth_r", "右嘴角", 39, 41, 54, 55),
    ("lip_u", "上唇", 25, 39, 39, 46), ("lip_d", "下唇", 25, 46, 39, 54), ("chin", "下巴", 18, 54, 46, 63),
]
KEYS = [r[0] for r in REGIONS]
REGION_ZH = [r[1] for r in REGIONS]
GROUPS = [("眉", [0, 1]), ("眼", [2, 3]), ("鼻颊", [4, 5, 6]), ("嘴", [7, 8, 9, 10, 11])]
GROUP_ZH = [g[0] for g in GROUPS]
# 7-class order: anger, disgust, fear, happiness, sadness, surprise, neutral
EXPECT = [[0, 1, 3], [2, 3], [0, 1, 3], [3, 2, 1], [0, 3], [0, 1, 3], []]
PHRASE = ["皱眉、眼睑收紧或抿嘴", "皱鼻、上唇上提", "抬眉聚眉、睁眼或嘴角横拉", "嘴角上扬、脸颊上提",
          "眉内侧上扬、嘴角下拉", "抬眉、睁眼、张嘴", ""]
CLASS_ZH = ["生气", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静"]

_CENTERS = np.arange(GRID) * CELL + CELL / 2.0
_MASKS = []
for _k, _z, _x0, _y0, _x1, _y1 in REGIONS:
    _m = np.zeros((GRID, GRID), bool)
    _m[np.ix_((_CENTERS >= _y0) & (_CENTERS < _y1), (_CENTERS >= _x0) & (_CENTERS < _x1))] = True
    _MASKS.append(_m)
_LO = np.maximum(1, np.arange(GRID) * CELL - 1)
_HI = np.minimum(P - 1, np.arange(GRID) * CELL + CELL + 1)
_AREA = (_HI - _LO)[:, None] * (_HI - _LO)[None, :]


def eyes_from_box(box):
    x, y, w, h = [float(v) for v in box[:4]]
    return (x + 0.31 * w, y + 0.38 * h), (x + 0.69 * w, y + 0.38 * h)


def patch_transform(e1, e2):
    """2x3 affine mapping image coordinates to patch coordinates (eyes sorted by x)."""
    (ax, ay), (bx, by) = sorted([tuple(map(float, e1)), tuple(map(float, e2))])
    d = math.hypot(bx - ax, by - ay)
    if d < 4:
        return None
    s = (EYE_R[0] - EYE_L[0]) / d
    c, si = (bx - ax) / d * s, (by - ay) / d * s
    # patch = R(-theta)*s*(img - eyeL) + EYE_L
    return np.array([[c, si, EYE_L[0] - (c * ax + si * ay)], [-si, c, EYE_L[1] - (-si * ax + c * ay)]], np.float64)


def sample_patch(bgr_or_gray, e1, e2):
    import cv2
    m = patch_transform(e1, e2)
    if m is None:
        return None
    gray = bgr_or_gray if bgr_or_gray.ndim == 2 else cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY)
    return cv2.warpAffine(gray, m, (P, P), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)


def prepare(gray):
    """[1 2 1] x [1 2 1] / 16 blur with edge clamping on a 64x64 grey patch (0..255)."""
    g = np.asarray(gray, np.float64).reshape(P, P)
    p = np.pad(g, 1, mode="edge")
    h = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4.0
    return (h[:-2] + 2 * h[1:-1] + h[2:]) / 4.0


def _solve4(A, b):
    A = [list(map(float, r)) + [float(v)] for r, v in zip(A, b)]
    for i in range(4):
        piv = max(range(i, 4), key=lambda r: abs(A[r][i]))
        if abs(A[piv][i]) < 1e-9:
            return None
        A[i], A[piv] = A[piv], A[i]
        for r in range(4):
            if r != i:
                f = A[r][i] / A[i][i]
                for c in range(i, 5):
                    A[r][c] -= f * A[i][c]
    return [A[i][4] / A[i][i] for i in range(4)]


def _fit(u, v, w, xs, ys):
    sw = float(w.sum())
    if sw <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    if np.count_nonzero(w) >= 8:
        # rows: u -> [x, -y, 1, 0], v -> [y, x, 0, 1]
        sxx = float((w * (xs * xs + ys * ys)).sum())
        sx, sy = float((w * xs).sum()), float((w * ys).sum())
        A = [[sxx, 0.0, sx, sy], [0.0, sxx, -sy, sx], [sx, -sy, sw, 0.0], [sy, sx, 0.0, sw]]
        b = [float((w * (xs * u + ys * v)).sum()), float((w * (-ys * u + xs * v)).sum()), float((w * u).sum()), float((w * v).sum())]
        p = _solve4(A, b)
        if p is not None:
            return p
    return [0.0, 0.0, float((w * u).sum()) / sw, float((w * v).sum()) / sw]


def pair_motion(a, b):
    """Prepared patches a (earlier) and b (later) -> (12 region residuals, head motion, cell residual grid)."""
    gx = np.zeros((P, P)); gy = np.zeros((P, P))
    gx[:, 1:-1] = (b[:, 2:] - b[:, :-2] + a[:, 2:] - a[:, :-2]) * 0.25
    gy[1:-1, :] = (b[2:, :] - b[:-2, :] + a[2:, :] - a[:-2, :]) * 0.25
    gt = (b - b.mean()) - (a - a.mean())
    def box(q):  # sum of q over every cell's 6x6 window (clipped to [1, P-1)), via an integral image
        S = np.zeros((P + 1, P + 1)); S[1:, 1:] = q.cumsum(0).cumsum(1)
        return S[np.ix_(_HI, _HI)] - S[np.ix_(_LO, _HI)] - S[np.ix_(_HI, _LO)] + S[np.ix_(_LO, _LO)]
    n = _AREA
    sxx, sxy, syy = box(gx * gx) / n, box(gx * gy) / n, box(gy * gy) / n
    sxt, syt = box(gx * gt) / n, box(gy * gt) / n
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    lam = tr / 2 - np.sqrt(np.maximum(0.0, (sxx - syy) ** 2 / 4 + sxy * sxy))
    textured = tr >= TEX
    full = textured & (lam > 0.05 * tr) & (det > 1e-9)
    safe_det = np.where(full, det, 1.0); safe_tr = np.where(textured, tr, 1.0)
    u = np.where(full, (-syy * sxt + sxy * syt) / safe_det, -sxt / safe_tr)
    v = np.where(full, (sxy * sxt - sxx * syt) / safe_det, -syt / safe_tr)
    w = np.where(full, 1.0, np.where(textured, 0.5, 0.0))
    u = np.where(textured, np.clip(u, -CLAMP, CLAMP), 0.0); v = np.where(textured, np.clip(v, -CLAMP, CLAMP), 0.0)
    xs = np.broadcast_to(_CENTERS - P / 2.0, (GRID, GRID))
    ys = np.broadcast_to((_CENTERS - P / 2.0)[:, None], (GRID, GRID))
    p = _fit(u, v, w, xs, ys)
    res = np.hypot(u - (p[0] * xs - p[1] * ys + p[2]), v - (p[1] * xs + p[0] * ys + p[3]))
    valid = np.sort(res[w > 0])
    if valid.size:
        thr = max(0.25, 2.5 * float(valid[(valid.size - 1) // 2]))
        w2 = np.where(res <= thr, w, 0.0)
        p = _fit(u, v, w2, xs, ys)
        res = np.hypot(u - (p[0] * xs - p[1] * ys + p[2]), v - (p[1] * xs + p[0] * ys + p[3]))
    res = np.where(w > 0, res, 0.0)
    e = np.maximum(0.0, res - NOISE)
    regions = [float(e[m].mean()) for m in _MASKS]
    head = math.hypot(p[2], p[3]) + 20.0 * math.hypot(p[0], p[1])
    return regions, head, e


class MotionExplainer:
    """Sliding-window motion state for one face. update() once per processed frame; reset() when the face is lost."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = None
        self.prev_t = None
        self.entries = []
        self.last_cost_ms = 0.0

    def update(self, gray_patch, t):
        import time
        t0 = time.perf_counter()
        if gray_patch is None:
            self.reset()
            return self.result()
        cur = prepare(gray_patch)
        if self.prev is not None and 0 < t - self.prev_t <= MAX_GAP_S:
            regions, head, _ = pair_motion(self.prev, cur)
            self.entries.append((t, regions, head))
        elif self.prev is not None:
            self.entries = []
        self.prev, self.prev_t = cur, t
        self.entries = [x for x in self.entries if x[0] > t - WINDOW_S - 1e-6]
        self.last_cost_ms = (time.perf_counter() - t0) * 1000
        return self.result()

    def result(self):
        sums = [0.0] * 12
        head = 0.0
        for _, r, h in self.entries:
            for i in range(12):
                sums[i] += r[i]
            head += h
        scores = [min(1.0, s / SAT) for s in sums]
        groups = [max(scores[i] for i in idx) for _, idx in GROUPS]
        return dict(ready=bool(self.entries), regions=scores, groups=groups, head=head, head_large=head > HEAD_MAX)


def is_micro(k, state, m):
    return bool(m and m["ready"] and not m["head_large"] and k == 6 and state != "uncertain" and max(m["regions"]) >= MOVE)


def explain(k, state, m):
    """Rule-based '判断依据' line (reference only)."""
    if m is None or not m["ready"]:
        return "运动解释（实验）：等待连续画面…"
    if m["head_large"]:
        return "判断依据（参考）：头部移动较大，局部运动暂不解释"
    if k < 0 or state == "uncertain":
        return "判断依据（参考）：模型得分偏低，暂不解释"
    moved = [g for g in range(4) if m["groups"][g] >= MOVE]
    names = lambda gs: "、".join(GROUP_ZH[g] for g in gs)
    if k == 6:
        if moved:
            return f"微动（实验）：{names(moved)} 有细微运动，模型仍判为平静"
        return "判断依据（参考）：平静，面部各区域无明显运动"
    if not moved:
        return f"判断依据（参考）：「{CLASS_ZH[k]}」来自静态外观，当前无明显局部运动"
    matched = [g for g in EXPECT[k] if g in moved]
    if matched:
        return f"判断依据（参考）：「{CLASS_ZH[k]}」＋ {names(matched)} 区域运动，符合常见的{PHRASE[k]}"
    return f"判断依据（参考）：「{CLASS_ZH[k]}」；运动在 {names(moved)}，与常见的{PHRASE[k]}不同，仅供参考"


# ---------------------------------------------------------------- synthetic sequences shared by all platforms' tests
def synthetic_patch(kind, frame):
    """Deterministic 64x64 texture; kind: still / head (shift+rotate+scale) / mouth, brow, subtle (local)."""
    ys, xs = np.mgrid[0:P, 0:P].astype(np.float64)
    f = float(frame)
    X, Y = xs.copy(), ys.copy()
    if kind == "head":
        a = 0.012 * f; s = 1 + 0.006 * f
        cx, cy = 32.0, 32.0
        dx, dy = X - cx, Y - cy
        X = cx + (math.cos(a) * dx + math.sin(a) * dy) / s - 0.7 * f
        Y = cy + (-math.sin(a) * dx + math.cos(a) * dy) / s - 0.45 * f
    elif kind in ("mouth", "brow", "subtle"):
        cx, cy = (18.0, 14.0) if kind == "brow" else (32.0, 50.0)
        amp = 0.35 if kind == "subtle" else 1.0
        g = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * 5.0 ** 2))
        X = X - 0.55 * amp * f * g
        Y = Y + (-0.45 if kind == "brow" else 0.35) * amp * f * g
    return (128 + 40 * np.sin(0.37 * X + 0.11 * Y) + 30 * np.sin(0.23 * Y - 0.19 * X + 1.0)
            + 20 * np.sin(0.71 * X) * np.cos(0.53 * Y) + 12 * np.cos(0.9 * Y + 0.3 * X))


def fixtures():
    out = {}
    for kind in ["still", "head", "mouth", "brow", "subtle"]:
        mx = MotionExplainer()
        r = None
        for f in range(8):
            r = mx.update(synthetic_patch(kind, f), f / 15.0)
        out[kind] = dict(regions=[round(v, 6) for v in r["regions"]], groups=[round(v, 6) for v in r["groups"]], head=round(r["head"], 6))
    return out


if __name__ == "__main__":
    import json
    import sys
    data = dict(spec="EmoNexus 4.0 motion layer", frames=8, fps=15, keys=KEYS, groups=GROUP_ZH, cases=fixtures())
    text = json.dumps(data, ensure_ascii=False, indent=1)
    if len(sys.argv) > 1:
        open(sys.argv[1], "w", encoding="utf-8").write(text + "\n")
    print(text)
