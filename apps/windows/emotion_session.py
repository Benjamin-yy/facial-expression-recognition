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

CLASSES = ["anger", "contempt", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]
ZH = ["生气", "轻蔑", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静"]
EMOJI = ["😠", "😏", "🤢", "😨", "😊", "😢", "😮", "😐"]
COLORS = ["#e5737a", "#b48b6c", "#72ad86", "#9d86c6", "#eeb44f", "#6f97cc", "#ef9a6b", "#9aa3b5"]
N = len(CLASSES)
NEUTRAL = CLASSES.index("neutral")


def friendly(index, confidence):
    """Coarse, friendly wording; the percentage stays as secondary detail."""
    if index < 0:
        return "未检测到人脸"
    if index == NEUTRAL:
        return "平静"
    name = ZH[index]
    if confidence < 0.6:
        return "有点" + name
    if confidence >= 0.85:
        return "很" + name
    return name


class Stabilizer:
    def __init__(self, alpha=0.3, window=5, hold=3, min_conf=0.45, weak_neutral=0.25, neutral=NEUTRAL):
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
        if self.ema[shown] < self.min_conf:
            if shown != self.neutral and self.ema[self.neutral] >= self.weak_neutral:
                return self.neutral, "weak", list(self.ema)
            return shown, "uncertain", list(self.ema)
        return shown, state, list(self.ema)

    def single(self, probs):
        """Photo mode: no temporal smoothing, same confidence gate."""
        self.reset()
        p = [float(v) for v in probs]
        s = sum(p) or 1.0
        p = [v / s for v in p]
        top = max(range(len(p)), key=p.__getitem__)
        if p[top] < self.min_conf:
            if top != self.neutral and p[self.neutral] >= self.weak_neutral:
                return self.neutral, "weak", p
            return top, "uncertain", p
        return top, "stable", p


def headline(index, state, probs):
    if index < 0 or probs is None:
        return "未检测到人脸"
    if state == "uncertain":
        return "识别中…"
    return friendly(index, probs[index])


class EmotionSession:
    def __init__(self, mode="camera", model=""):
        self.mode, self.model = mode, model
        self.started = datetime.now().isoformat(timespec="seconds")
        self.clock = time.monotonic()
        self.samples = []
        self.last = -1.0
        self._sums, self._counts = [0.0] * N, [0] * N
        self._valid = self._switches = self._pairs = self._label_switches = 0
        self._confidence = self._delta = 0.0
        self._previous = self._cached = None
        self._last_label = None

    def add(self, probs, timestamp=None, force=False, label=None):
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
        self.samples.append(dict(t=round(t, 3), p=p, k=k))
        self.last = t
        self._cached = None
        if p is None:
            self._previous = None
            return True
        self._valid += 1
        for i in range(N):
            self._sums[i] += p[i]
        self._counts[top] += 1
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
        lines.append("以上只是表情识别模型的统计，不代表真实情绪、心理状态或性格。")
        return "".join(lines)

    def payload(self):
        return dict(version="2.2", started=self.started, mode=self.mode, model=self.model,
                    classes=CLASSES, summary=self.summary(), narrative=self.narrative(), timeline=self.samples)

    def html_report(self, dark=False):
        s = self.summary()
        cx, cy, R = 190, 170, 120
        def pt(i, r):
            a = i * 2 * math.pi / N - math.pi / 2
            return cx + r * math.cos(a), cy + r * math.sin(a)
        grid = "".join('<polygon points="%s" fill="none" stroke="var(--line)"/>' % " ".join("%.1f,%.1f" % pt(i, R * lv) for i in range(N)) for lv in (.25, .5, .75, 1))
        axes = "".join('<line x1="%d" y1="%d" x2="%.1f" y2="%.1f" stroke="var(--line)"/><text x="%.1f" y="%.1f" text-anchor="middle">%s</text>'
                       % (cx, cy, *pt(i, R), pt(i, R + 22)[0], pt(i, R + 22)[1] + 5, ZH[i]) for i in range(N))
        radar = " ".join("%.1f,%.1f" % pt(i, R * max(v, .01)) for i, v in enumerate(s["means"]))
        bars = "".join(f'<div class="row"><span>{ZH[i]}</span><div class="track"><div style="width:{v*100:.2f}%;background:{COLORS[i]}"></div></div><b>{v:.1%}</b></div>' for i, v in enumerate(s["means"]))
        shares = "".join(f'<div class="row"><span>{ZH[i]}</span><div class="track"><div style="width:{v*100:.2f}%;background:{COLORS[i]}"></div></div><b>{v:.0%}</b></div>' for i, v in enumerate(s["shares"]) if v > 0)
        total = max(s["duration"], 1)
        rects = []
        for i, v in enumerate(self.samples):
            end = self.samples[i + 1]["t"] if i + 1 < len(self.samples) else v["t"] + 0.5
            width = max(0.1, min(end - v["t"], .75) / total * 960)
            color = COLORS[v["k"]] if v["p"] is not None and v.get("k") is not None else "#c9cedb"
            rects.append(f'<rect x="{v["t"]/total*960:.2f}" y="4" width="{width:.2f}" height="38" rx="2" fill="{color}"/>')
        top = ZH[CLASSES.index(s["dominant"])] if s["dominant"] else "暂无"
        stability = f'{s["stability"]:.1%}' if s["stability"] is not None else "样本不足"
        flips = f'{s["flips_per_min"]:.1f} 次/分' if s["flips_per_min"] is not None else "样本不足"
        legend = "".join(f'<i style="background:{c}"></i>{z}' for c, z in zip(COLORS, ZH))
        return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EmoNexus 情绪画像</title>
<style>:root{{--bg:#f4f5fb;--card:#fff;--ink:#262b45;--muted:#7f86a0;--line:#e3e5f0;--accent:#6366d9}}@media(prefers-color-scheme:dark){{:root{{--bg:#12131c;--card:#1c1e2b;--ink:#eceefb;--muted:#9aa0bd;--line:#2d3044;--accent:#8b8ff0}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,"PingFang SC","Microsoft YaHei",system-ui,sans-serif}}main{{max-width:1000px;margin:32px auto;padding:20px}}section{{background:var(--card);border-radius:24px;padding:26px;margin:16px 0;box-shadow:0 1px 2px #0000000d}}
h1{{font-size:34px;margin:6px 0}}h2{{font-size:19px;margin:0 0 12px}}p,small{{color:var(--muted)}}.grid{{display:flex;flex-wrap:wrap;gap:26px;align-items:center}}.metric{{min-width:150px}}.metric b{{display:block;font-size:26px;color:var(--accent)}}
.row{{display:flex;align-items:center;gap:12px;margin:11px 0}}.row span{{width:42px}}.row b{{width:58px;text-align:right;font-weight:600}}.track{{flex:1;height:10px;background:var(--line);border-radius:9px;overflow:hidden}}.track div{{height:100%;border-radius:9px}}
svg{{max-width:100%}}text{{font-size:14px;fill:var(--muted)}}.legend{{color:var(--muted);font-size:13px}}.legend i{{display:inline-block;width:10px;height:10px;border-radius:5px;margin:0 4px 0 12px}}.note{{font-size:15px;line-height:1.8;color:var(--ink)}}@media print{{section{{break-inside:avoid}}}}</style>
<main><small>灵犀 EmoNexus · 情绪画像 v2.2</small><h1>本次情绪画像</h1><p>{html.escape(self.started)} · {html.escape(self.mode)} · {html.escape(self.model)}</p>
<section class="grid"><div class="metric">主要表情<b>{top}</b></div><div class="metric">有效采样<b>{s["samples"]}</b></div><div class="metric">观察时长<b>{s["duration"]:.1f} 秒</b></div><div class="metric">平均置信度<b>{s["confidence"]:.0%}</b></div><div class="metric">预测稳定度<b>{stability}</b></div><div class="metric">标签切换<b>{flips}</b></div></section>
<section><h2>小结</h2><p class="note">{html.escape(self.narrative())}</p></section>
<section><h2>八维表情画像</h2><div class="grid"><svg width="380" height="350" viewBox="0 0 380 350">{grid}{axes}<polygon points="{radar}" fill="#7d80e055" stroke="var(--accent)" stroke-width="2.5"/></svg><div style="flex:1;min-width:260px"><small>平均预测概率</small>{bars}</div></div></section>
<section><h2>主表情占比</h2>{shares or "<p>暂无</p>"}<p>各类别成为“显示标签”的采样比例。</p></section>
<section><h2>情绪时间轴</h2><svg viewBox="0 0 960 46" width="100%">{"".join(rects)}</svg><p>0 秒 → {s["duration"]:.1f} 秒 · 每 0.5 秒采样 · 灰色为未检测到人脸</p><div class="legend">{legend}</div></section>
</main></html>'''
