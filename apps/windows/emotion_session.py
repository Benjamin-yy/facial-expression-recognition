"""Session statistics: sampled predictions, never a diagnosis or personality assessment."""
import html
import json
import math
import time
from datetime import datetime

CLASSES = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]
ZH = ["生气", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静"]
COLORS = ["#dc7d82", "#87aa91", "#a28bbc", "#dfb968", "#7d9fc4", "#dd9d78", "#969eaf"]

class EmotionSession:
    def __init__(self, mode="camera", model=""):
        self.mode, self.model = mode, model
        self.started = datetime.now().isoformat(timespec="seconds")
        self.clock = time.monotonic()
        self.samples = []
        self.last = -1.0

    def add(self, probs, timestamp=None, force=False):
        t = time.monotonic() - self.clock if timestamp is None else float(timestamp)
        if not force and t - self.last < 0.5:
            return False
        if probs is None:
            p = None
        else:
            p = [float(x) for x in probs]
            if len(p) != 7 or any(not math.isfinite(x) or x < 0 for x in p) or sum(p) <= 0:
                raise ValueError("Expected seven finite nonnegative scores")
            total = sum(p); p = [v / total for v in p]
        self.samples.append(dict(t=round(t, 3), p=p))
        self.last = t
        return True

    def summary(self):
        valid = [s for s in self.samples if s["p"] is not None]
        n = len(valid)
        means = [sum(s["p"][i] for s in valid) / n if n else 0 for i in range(7)]
        tops = [max(range(7), key=lambda i:s["p"][i]) for s in valid]
        confidence = sum(max(s["p"]) for s in valid) / n if n else 0
        # Missing-face observations interrupt transitions; reconnecting is not a switch.
        switches, prev, deltas = 0, None, []
        for s in self.samples:
            p = s["p"]
            if p is None: prev = None; continue
            if prev is not None:
                if max(range(7), key=lambda i:prev[i]) != max(range(7), key=lambda i:p[i]): switches += 1
                deltas.append(sum(abs(p[i]-prev[i]) for i in range(7))/2)
            prev = p
        return dict(samples=n, observations=len(self.samples), duration=self.samples[-1]["t"] if self.samples else 0,
                    means=means, shares=[tops.count(i)/n if n else 0 for i in range(7)],
                    confidence=confidence, switches=switches,
                    stability=(1-sum(deltas)/len(deltas)) if deltas else None,
                    dominant=CLASSES[max(range(7), key=lambda i:means[i])] if n else None)

    def payload(self):
        return dict(version="2.1", started=self.started, mode=self.mode, model=self.model,
                    classes=CLASSES, summary=self.summary(), timeline=self.samples,
                    note="表情分类结果，仅描述本次画面；置信度不是情绪强度，也不用于心理诊断。")

    def html_report(self):
        s = self.summary()
        radar = []
        for i,v in enumerate(s["means"]):
            a = i*2*math.pi/7-math.pi/2
            radar.append(f"{180+125*v*math.cos(a):.1f},{160+125*v*math.sin(a):.1f}")
        axes = []
        for i,name in enumerate(ZH):
            a = i*2*math.pi/7-math.pi/2; x,y = 180+130*math.cos(a),160+130*math.sin(a)
            axes.append(f'<line x1="180" y1="160" x2="{x}" y2="{y}" stroke="#e1e5ee"/><text x="{180+150*math.cos(a)}" y="{165+150*math.sin(a)}" text-anchor="middle">{name}</text>')
        bars = ''.join(f'<div class="row"><span>{ZH[i]}</span><div class="track"><div style="width:{v*100:.2f}%;background:{COLORS[i]}"></div></div><b>{v:.1%}</b></div>' for i,v in enumerate(s["means"]))
        timeline = []
        total = max(s["duration"], 1)
        for i,v in enumerate(self.samples):
            end = self.samples[i+1]["t"] if i+1<len(self.samples) else v["t"]+0.5
            width = max(0.1, min(end-v["t"], .75)/total*960)
            color = COLORS[max(range(7),key=lambda k:v["p"][k])] if v["p"] else "#dfe3eb"
            timeline.append(f'<rect x="{v["t"]/total*960:.2f}" y="5" width="{width:.2f}" height="36" fill="{color}"/>')
        top = ZH[CLASSES.index(s["dominant"])] if s["dominant"] else "暂无有效人脸样本"
        stability = f'{s["stability"]:.1%}' if s["stability"] is not None else "样本不足"
        return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EmoNexus 情绪画像</title>
<style>body{{margin:0;background:#f3f4fa;color:#252c43;font-family:system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:980px;margin:40px auto;padding:24px}}section{{background:white;border-radius:24px;padding:28px;margin:18px 0}}h1{{font-size:36px;margin:10px 0}}h2{{font-size:20px}}p,small{{color:#70788f}}.grid{{display:flex;flex-wrap:wrap;gap:30px}}.metric{{min-width:160px}}.metric b{{display:block;font-size:27px;color:#6260bb}}.row{{display:flex;align-items:center;gap:14px;margin:16px 0}}.row span{{width:45px}}.row b{{width:62px}}.track{{flex:1;height:12px;background:#f0f1f6;border-radius:9px;overflow:hidden}}.track div{{height:100%;border-radius:9px}}svg{{max-width:100%}}text{{font-size:14px;fill:#70788f}}@media print{{body{{background:white}}main{{margin:0}}section{{break-inside:avoid}}}}</style>
<main><small>EmoNexus · SESSION INSIGHT · v2.1</small><h1>你的本次情绪画像</h1><p>{html.escape(self.started)} · {html.escape(self.mode)} · {html.escape(self.model)}</p>
<section class="grid"><div class="metric">主要表情<b>{top}</b></div><div class="metric">有效采样<b>{s["samples"]}</b></div><div class="metric">平均分类置信度<b>{s["confidence"]:.1%}</b></div><div class="metric">观察时长<b>{s["duration"]:.1f} 秒</b></div></section>
<section><h2>七维表情分布</h2><div class="grid"><svg width="360" height="330" viewBox="0 0 360 330">{''.join(axes)}<polygon points="{' '.join(radar)}" fill="#8381cc55" stroke="#7875c8" stroke-width="2"/></svg><div style="flex:1;min-width:260px">{bars}</div></div><p>雷达与条形图为各类别平均预测概率，不能解读为人格特征。</p></section>
<section><h2>Emotion Timeline · 表情时间轴</h2><svg viewBox="0 0 960 48" width="100%">{''.join(timeline)}</svg><p>0 秒 → {s["duration"]:.1f} 秒 · 每 0.5 秒采样 · 灰色表示未检测到人脸</p><p>类别切换 {s["switches"]} 次 · 相邻预测稳定度 {stability}</p><small>稳定度 = 1 − 相邻有效概率分布的平均总变差距离；单张照片不计算稳定度。</small></section>
<p>表情分类结果仅描述本次画面；置信度不是情绪强度，不用于心理诊断。画面与报告均在本机处理。</p></main></html>'''
