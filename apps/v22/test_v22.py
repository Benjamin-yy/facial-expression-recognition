"""v2.2 checks run in CI: model files, label stabiliser, session statistics, face alignment geometry."""
import hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "windows"))
import fer_core
from emotion_session import CLASSES, N, NEUTRAL, EmotionSession, Stabilizer, friendly, headline

for key in ("balanced", "fast"):
    folder = ROOT / "docs" / "model" / "v22" / key
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    assert cfg["classes"] == CLASSES, cfg["classes"]
    data = (folder / cfg["model_file"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == cfg["sha256"], key + " model hash mismatch"
    assert len(data) < 40e6
    m = fer_core.EmotionModel(str(folder), prefer_gpu=False)
    img = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    lm = [[280, 200], [360, 205], [320, 250], [290, 300], [350, 302]]
    p = m.predict(img, (230, 130, 180, 220, .9, lm))
    assert p.shape == (N,) and np.isfinite(p).all() and abs(p.sum() - 1) < 1e-4
    m.close()
    print(key, "model OK", cfg["inputs"], np.round(p, 3).tolist())

# alignment: tilted eyes come out level
m = fer_core.EmotionModel(str(ROOT / "docs/model/v22/fast"), prefer_gpu=False)
import cv2
img = np.zeros((400, 400, 3), np.uint8); a = np.radians(20); c = (200, 200)
rot = lambda x, y: [c[0] + (x - c[0]) * np.cos(a) - (y - c[1]) * np.sin(a), c[1] + (x - c[0]) * np.sin(a) + (y - c[1]) * np.cos(a)]
L, R = rot(170, 180), rot(230, 180)
cv2.circle(img, tuple(int(v) for v in L), 6, (255, 0, 0), -1); cv2.circle(img, tuple(int(v) for v in R), 6, (0, 255, 0), -1)
crop = m._crop(img, (130, 130, 140, 140, .9, [L, R, rot(200, 210), rot(180, 240), rot(220, 240)]), 112)
yl = np.argwhere(crop[..., 0] > 128)[:, 0].mean(); yr = np.argwhere(crop[..., 1] > 128)[:, 0].mean()
assert abs(yl - yr) < 2, (yl, yr)
print("alignment OK", yl, yr)

one = lambda k, v=.86: [v if i == k else (1 - v) / (N - 1) for i in range(N)]
s = Stabilizer()
for _ in range(5): s.update(one(4))
assert s.update(one(5))[0] == 4
for _ in range(9): r = s.update(one(5))
assert r[0] == 5 and s.switches == 1
s = Stabilizer()
for i in range(40): s.update(one(4 if i % 2 == 0 else 5))
assert s.switches <= 1, s.switches
assert Stabilizer().single([1 / N] * N)[1] == "uncertain"
r = Stabilizer().single([.05, .02, .03, .05, .40, .05, .05, .35])
assert r[0] == NEUTRAL and headline(*r) == "平静"
assert friendly(4, .5) == "有点开心" and friendly(4, .7) == "开心" and friendly(4, .9) == "很开心"
s = Stabilizer(); s.update(one(4)); assert s.update(None)[0] == -1 and s.update(one(5))[0] == 5
print("stabiliser OK")

log = EmotionSession("camera", "test")
for i in range(60): log.add(one(4 if i < 30 else NEUTRAL, .4), i * .5, label=4 if i < 30 else NEUTRAL)
sm = log.summary()
assert sm["label_switches"] == 1 and abs(sm["flips_per_min"] - 2) < .01 and sm["samples"] == 60
log.add(None, 30.5); log.add(one(2), 31)
assert log.summary()["switches"] == 1  # missing face breaks the transition count
assert "<html" in log.html_report() and "统计" in log.narrative()
print("session OK")
print("ALL V2.2 CHECKS PASSED")
