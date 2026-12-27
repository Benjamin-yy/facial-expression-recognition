"""EmoNexus 2.2 shared logic: label stabiliser and session statistics.

Same rules as Android (Stabilizer.kt) and the web page (docs/app.js):
  EMA on probabilities (alpha 0.3) -> 5-frame majority vote -> hysteresis (a new label must win 3 frames in a row)
  -> confidence gate (top < 0.45: "平静" if neutral >= 0.25, otherwise "识别中…").
Statistics describe model outputs only; they are not a diagnosis or personality assessment.
"""
import html
import math
import time
from collections import Counter, deque
from datetime import datetime

CLASSES = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]
ZH = ["生气", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静"]
EMOJI = ["😠", "🤢", "😨", "😊", "😢", "😮", "😐"]
COLORS = ["#e5737a", "#72ad86", "#9d86c6", "#eeb44f", "#6f97cc", "#ef9a6b", "#9aa3b5"]
N = len(CLASSES)
NEUTRAL = CLASSES.index("neutral")


def friendly(index, confidence=0):
    return ZH[index] if 0 <= index < N else "—"


class Stabilizer:
    def __init__(self, alpha=0.3, window=5, hold=3, min_conf=0.0, weak_neutral=0.0, neutral=NEUTRAL):
        self.alpha, self.window, self.hold = float(alpha), int(window), int(hold)
        self.min_conf, self.weak_neutral, self.neutral = float(min_conf), float(weak_neutral), neutral
        self.reset()

    @classmethod
    def from_config(cls, cfg, strength=1.0):
        g = (cfg or {}).get("gate", {})
        alpha = min(1.0, max(0.05, g.get("ema_alpha", 0.3) / max(strength, 1e-3)))
        hold = max(1, round(g.get("hysteresis_frames", 3) * strength))
        return cls(alpha, g.get("vote_window", 5), hold, g.get("min_confidence", 0.45), g.get("weak_neutral", 0.25))

    def reset(self):
        self.ema = None
        self.history = deque(maxlen=self.window)
        self.shown = -1
        self.pending, self.pending_count = -1, 0
        self.switches = 0
        self.frames = 0

    def update(self, probs):
        """Returns (display_index, state, smoothed_probs). state: none | uncertain | weak | stable | changing."""
        if probs is None:
            self.ema = None
            self.history.clear()
            self.shown = -1
            self.pending, self.pending_count = -1, 0
            return -1, "none", None
        p = [float(v) for v in probs]
        if len(p)!=N or any(not math.isfinite(v) or v<0 for v in p) or sum(p)<=0:
            raise ValueError("Expected seven finite nonnegative scores")
        s = sum(p) or 1.0
        p = [v / s for v in p]
        self.ema = p if self.ema is None else [self.alpha * a + (1 - self.alpha) * b for a, b in zip(p, self.ema)]
        top = max(range(len(self.ema)), key=self.ema.__getitem__)
        self.history.append(top)
        self.frames += 1
        counts = Counter(self.history)
        best = max(counts.values())
        tied = [k for k, c in counts.items() if c == best]
        vote = top if top in tied else next(k for k in reversed(self.history) if k in tied)
        state = "stable"
        if self.shown < 0:
            self.shown = vote
        elif vote != self.shown:
            if vote == self.pending:
                self.pending_count += 1
            else:
                self.pending, self.pending_count = vote, 1
            if self.pending_count >= self.hold:
                self.shown, self.switches = vote, self.switches + 1
                self.pending, self.pending_count = -1, 0
            else:
                state = "changing"
        else:
            self.pending, self.pending_count = -1, 0
        shown = self.shown
        return shown, state, list(self.ema)

    def single(self, probs):
        """Photo mode: no temporal smoothing, same confidence gate."""
        self.reset()
        p = [float(v) for v in probs]
        if len(p)!=N or any(not math.isfinite(v) or v<0 for v in p) or sum(p)<=0:
            raise ValueError("Expected seven finite nonnegative scores")
        s = sum(p) or 1.0
        p = [v / s for v in p]
        top = max(range(len(p)), key=p.__getitem__)
        return top, "stable", p


def headline(index, state, probs):
    return ZH[index] if probs is not None and 0 <= index < N else "—"


class EmotionSession:
    def __init__(self, mode="camera", model=""):
        self.mode, self.model = mode, model
        self.started = datetime.now().isoformat(timespec="seconds")
        self.clock = time.monotonic()
        self.samples = []
        self.markers = []
        self.title = "日常观察"
        self.last = -1.0
        self._sums, self._counts = [0.0] * N, [0] * N
        self._valid = self._switches = self._pairs = self._label_switches = 0
        self._confidence = self._delta = 0.0
        self._previous = self._cached = None
        self._last_label = None

    def add(self, probs, timestamp=None, force=False, label=None, motion=None, micro=False):
        t = time.monotonic() - self.clock if timestamp is None else float(timestamp)
        if not force and t - self.last < 0.5:
            return False
        if probs is None:
            p = None
        else:
            p = [float(x) for x in probs]
            if len(p) != N or any(not math.isfinite(x) or x < 0 for x in p) or sum(p) <= 0:
                raise ValueError(f"Expected {N} finite nonnegative scores")
            total = sum(p)
            p = [v / total for v in p]
        top = None if p is None else max(range(N), key=p.__getitem__)
        k = top if label is None or p is None else int(label)
        sample = dict(t=round(t, 3), p=p, k=k)
        # 4.0 运动解释层 (optional): 12 region scores, head motion, 微动 flag
        if p is not None and motion and motion.get("ready") and all(math.isfinite(v) for v in motion["regions"]) and math.isfinite(motion["head"]):
            sample.update(m=[round(float(v), 3) for v in motion["regions"]], h=round(float(motion["head"]), 2), mi=1 if micro else 0)
        self.samples.append(sample)
        self.last = t
        self._cached = None
        if p is None:
            self._previous = None
            self._last_label = None
            return True
        self._valid += 1
        for i in range(N):
            self._sums[i] += p[i]
        self._counts[k] += 1
        self._confidence += p[top]
        if self._last_label is not None and k != self._last_label:
            self._label_switches += 1
        self._last_label = k
        if self._previous is not None:
            self._switches += int(max(range(N), key=self._previous.__getitem__) != top)
            self._delta += sum(abs(p[i] - self._previous[i]) for i in range(N)) / 2
            self._pairs += 1
        self._previous = p
        return True

    def summary(self):
        if self._cached is not None:
            return self._cached
        n = self._valid
        means = [v / n if n else 0 for v in self._sums]
        duration = self.samples[-1]["t"] if self.samples else 0
        face_minutes = n * 0.5 / 60
        self._cached = dict(samples=n, observations=len(self.samples), duration=duration,
                            means=means, shares=[v / n if n else 0 for v in self._counts],
                            confidence=self._confidence / n if n else 0, switches=self._switches,
                            label_switches=self._label_switches,
                            flips_per_min=self._label_switches / face_minutes if face_minutes >= 0.25 else None,
                            stability=1 - self._delta / self._pairs if self._pairs else None,
                            dominant=CLASSES[max(range(N), key=means.__getitem__)] if n else None)
        return self._cached

    def motion_summary(self):
        v = [x for x in self.samples if x.get("m") is not None and x["p"] is not None]
        groups = [0.0] * 4
        for x in v:
            for g, idx in enumerate([[0, 1], [2, 3], [4, 5, 6], [7, 8, 9, 10, 11]]):
                groups[g] += max(x["m"][i] for i in idx) / len(v)
        return dict(samples=len(v), micro=sum(1 for x in v if x.get("mi")), groups=groups)

    def top_shares(self, k=3):
        """The k most shown labels with their share of valid samples, e.g. [("开心", 0.6), ...]."""
        s = self.summary()
        if not s["samples"]:
            return []
        order = sorted(range(N), key=lambda i: -s["shares"][i])[:k]
        return [(ZH[i], s["shares"][i]) for i in order if s["shares"][i] > 0]

    def narrative(self):
        """Short Chinese summary of the session, worded as observations of model output."""
        s = self.summary()
        if not s["samples"]:
            return "本次没有检测到人脸，暂无可总结的记录。"
        order = sorted(range(N), key=lambda i: -s["means"][i])
        first, second = order[0], order[1]
        lines = [f"本次共记录 {s['duration']:.0f} 秒、{s['samples']} 个有效采样。",
                 f"模型输出以「{ZH[first]}」为主（平均 {s['means'][first]:.0%}），其次是「{ZH[second]}」（{s['means'][second]:.0%}）。"]
        if s["stability"] is not None:
            level = "非常平稳" if s["stability"] >= 0.9 else "较平稳" if s["stability"] >= 0.75 else "变化较多"
            lines.append(f"相邻采样的预测稳定度 {s['stability']:.0%}，表情{level}。")
        if s["flips_per_min"] is not None:
            lines.append(f"显示标签每分钟切换约 {s['flips_per_min']:.1f} 次。")
        m = self.motion_summary()
        if m["samples"]:
            g = max(range(4), key=m["groups"].__getitem__)
            lines.append(f"运动解释层（实验）：{m['samples']} 个采样带有局部运动数据，其中 {m['micro']} 个为「微动」（模型判为平静时出现局部细微运动）；"
                         f"平均运动最明显的部位是「{['眉', '眼', '鼻颊', '嘴'][g]}」。这只是去除头部移动后的局部运动统计，不是微表情识别。")
        lines.append("以上只是表情识别模型的统计，不代表真实情绪、心理状态或性格。")
        return "".join(lines)

    def payload(self):
        return dict(version="4.0", motion_summary=self.motion_summary(), title=self.title, markers=self.markers, started=self.started, mode=self.mode, model=self.model,
                    classes=CLASSES, summary=self.summary(), narrative=self.narrative(), timeline=self.samples)

    def mark(self, label="关键时刻"):
        if not self.samples:
            return False
        self.markers.append(dict(t=self.samples[-1]["t"], label=str(label)))
        return True

    def csv(self):
        import csv, io
        out=io.StringIO();writer=csv.writer(out)
        keys=["brow_l","brow_r","eye_l","eye_r","nose","cheek_l","cheek_r","mouth_l","mouth_r","lip_u","lip_d","chin"]
        motion=any(x.get("m") is not None for x in self.samples)   # 4.0: optional motion columns
        writer.writerow(["seconds","label"]+CLASSES+([f"motion_{k}" for k in keys]+["head_motion","micro"] if motion else []))
        for x in self.samples:
            extra=(x["m"]+[x["h"],x["mi"]] if x.get("m") is not None else [""]*14) if motion else []
            writer.writerow([x["t"],CLASSES[x["k"]] if x["p"] is not None else ""]+(x["p"] or [""]*N)+extra)
        return "\ufeff"+out.getvalue()

    def html_report(self, dark=False):
        import json, sys
        from pathlib import Path
        root=Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parent))
        candidates=[root/"assets/report.html",Path(__file__).resolve().parent.parent/"shared/report.html"]
        template=next(p for p in candidates if p.is_file()).read_text(encoding="utf-8")
        return template.replace("__PAYLOAD__",json.dumps(self.payload(),ensure_ascii=False).replace("</","<\\/"))
