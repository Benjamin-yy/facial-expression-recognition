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
        alpha = min(1.0, max(0.05, g.get("ema_alpha", 0.3) / max(strength, 1e…10982 tokens truncated…v>').join('');
el('narrative').textContent=V.length?'本次以'+Z[top]+'为主，平均得分 '+pct(means[top])+'。沿着时间轴回看，找到每一次变化。':'本次暂无有效采样。';
function bars(p){return p.map((v,i)=>'<div class="row"><span>'+Z[i]+'</span><div class="track"><i style="width:'+v*100+'%;background:'+colors[i]+'"></i></div><b>'+pct(v)+'</b></div>').join('')}
el('bars').innerHTML=bars(means);el('legend').innerHTML=Z.map((z,i)=>'<span><i style="background:'+colors[i]+'"></i>'+z+'</span>').join('');
function point(i,r){let a=i*2*Math.PI/7-Math.PI/2;return [170+r*Math.cos(a),155+r*Math.sin(a)]}let svg='';[.25,.5,.75,1].forEach(l=>svg+='<polygon points="'+C.map((_,i)=>point(i,110*l).join(',')).join(' ')+'" fill="none" stroke="var(--line)"/>');C.forEach((_,i)=>{let p=point(i,135);svg+='<text x="'+p[0]+'" y="'+(p[1]+5)+'" text-anchor="middle">'+Z[i]+'</text>'});svg+='<polygon points="'+means.map((v,i)=>point(i,110*Math.max(.015,v)).join(',')).join(' ')+'" fill="#8e80ee44" stroke="var(--accent)" stroke-width="2.5"/>';el('radar').innerHTML=svg;
el('seek').max=Math.max(0,T.length-1);function seek(){let x=T[+el('seek').value];el('momentLabel').textContent=x?.p?Z[x.k]:'—';el('momentTime').textContent=fmt(x?.t||0)+' / '+fmt(duration);el('momentBars').innerHTML=bars(x?.p||C.map(()=>0));draw()}el('seek').oninput=seek;
function draw(){let cv=el('timeline'),r=cv.getBoundingClientRect(),dpr=window.devicePixelRatio||1;cv.width=r.width*dpr;cv.height=64*dpr;let g=cv.getContext('2d');g.scale(dpr,dpr);T.forEach((x,i)=>{let n=T[i+1],w=(n?Math.min(.75,n.t-x.t):.5)/Math.max(1,duration)*r.width;g.fillStyle=x.p?colors[x.k]:'#bbb';g.fillRect(x.t/Math.max(1,duration)*r.width,4,Math.max(1,w),56)});let x=T[+el('seek').value];if(x){let p=x.t/Math.max(1,duration)*r.width;g.strokeStyle=getComputedStyle(document.body).color;g.lineWidth=2;g.beginPath();g.moveTo(p,0);g.lineTo(p,64);g.stroke()}}
const marks=D.markers||[];el('marks').innerHTML=marks.length?marks.map(m=>'<div class="mark"><b>'+fmt(m.t)+'</b><span>'+esc(m.label||'标记')+'</span></div>').join(''):'<span class="muted">暂无标记</span>';
let M=C.map(()=>C.map(()=>0));for(let i=1;i<T.length;i++){let a=T[i-1],b=T[i];if(a.p&&b.p&&a.k!==b.k&&b.t-a.t<1)M[a.k][b.k]++}let mx=Math.max(1,...M.flat()),html='<div></div>'+Z.map(z=>'<div>'+z+'</div>').join('');M.forEach((row,i)=>{html+='<div>'+Z[i]+'</div>'+row.map(v=>'<div style="background:rgba(117,104,220,'+(v ? .15+.7*v/mx : 0)+')">'+(v||'·')+'</div>').join('')});el('matrix').innerHTML=html;
function save(name,text,type){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
function downloadJSON(){save('EmoNexus-session.json',JSON.stringify(D,null,2),'application/json')}
function downloadCSV(){let rows=[['seconds','label',...C],...T.map(x=>[x.t,x.p?C[x.k]:'',...(x.p||C.map(()=>''))])];save('EmoNexus-timeline.csv','\ufeff'+rows.map(r=>r.join(',')).join('\r\n'),'text/csv;charset=utf-8')}
window.onresize=draw;seek();
</script></html>
