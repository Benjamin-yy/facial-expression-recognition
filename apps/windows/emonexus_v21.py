"""EmoNexus 2.1 desktop: local models, timeline, portrait and portable exports."""
import json
import math
import os
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageDraw, ImageTk
import fer_app as legacy
import fer_core
from emotion_session import EmotionSession, CLASSES, ZH, COLORS

BG, CARD, INK, MUTED, ACCENT = "#f3f4fa", "#ffffff", "#293047", "#80879d", "#7773c8"

def model_root():
    here = Path(legacy.app_dir())
    for folder in [here / "model", here.parent / "v21" / "model"]:
        if (folder / "balanced" / "config.json").is_file(): return folder
    raise FileNotFoundError("缺少 v2.1 model 文件夹，请完整解压安装包")

def output_root():
    folder = Path.home() / "Documents" / "EmoNexus"
    folder.mkdir(parents=True, exist_ok=True)
    return folder

class App(legacy.App):
    def __init__(self, root):
        self.session = None
        self.saved_report = None
        self.snapshot = None
        self.current_probs = None
        self.preset = "balanced"
        self.profile_folder = None
        super().__init__(root)
        root.title("灵犀EmoNexus")
        root.minsize(800, 600)
        width = min(1200, max(800, root.winfo_screenwidth() - 60))
        height = min(880, max(600, root.winfo_screenheight() - 100))
        root.geometry(f"{width}x{height}+20+20")
        self.model_dir = str(model_root() / "balanced")
        self.set_status("就绪")

    def _button(self, parent, label, command, primary=False):
        return tk.Button(parent, text=label, command=command, bg=ACCENT if primary else "#ebeaf5",
                         fg="white" if primary else INK, relief="flat", bd=0,
                         font=("Microsoft YaHei UI", 10), padx=16, pady=10, cursor="hand2")

    def _build_ui(self):
        self.root.configure(bg=BG)
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=0)
        self.root.grid_rowconfigure(1, weight=1)
        style = ttk.Style(); style.theme_use("clam")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(15, 9), background="#e8e7f3", foreground=INK)
        style.map("TNotebook.Tab", background=[("selected", "white")])
        header = tk.Frame(self.root, bg=BG); header.grid(row=0,column=0,columnspan=2,sticky="ew",padx=25,pady=(20,14))
        tk.Label(header,text="灵犀",font=("Microsoft YaHei UI",29,"bold"),fg=INK,bg=BG).pack(side="left")
        tk.Label(header,text="  EmoNexus",justify="left",font=("Microsoft YaHei UI",10),fg=MUTED,bg=BG).pack(side="left")
        self.preset_var = tk.StringVar(value="精度 · DDAMFN++")
        chooser = ttk.Combobox(header, textvariable=self.preset_var, state="readonly", width=28,
                              values=["精度 · DDAMFN++", "极速 · MobileFaceNet"])
        chooser.pack(side="right",padx=8); chooser.bind("<<ComboboxSelected>>",self.change_preset)
        self._button(header,"我的模型",self.choose_custom).pack(side="right")
        left = tk.Frame(self.root,bg=BG); left.grid(row=1,column=0,sticky="nsew",padx=(25,15))
        left.grid_rowconfigure(0,weight=1); left.grid_columnconfigure(0,weight=1)
        self.view = tk.Label(left,bg="#e6e7f1",fg=MUTED,text="开启摄像头，记录当下\n或选择一张照片开始分析",
                             font=("Microsoft YaHei UI",16),compound="center",width=1,height=1)
        self.view.grid(row=0,column=0,sticky="nsew")
        actions = tk.Frame(left,bg=BG); actions.grid(row=1,column=0,sticky="ew",pady=12)
        self.btn_start=self._button(actions,"开启摄像头",self.toggle_camera,True); self.btn_start.pack(side="left",padx=(0,6))
        self.btn_switch=self._button(actions,"切换镜头",self.switch_camera); self.btn_switch.pack(side="left",padx=6); self.btn_switch.config(state="disabled")
        self._button(actions,"选择照片",self.open_image).pack(side="left",padx=6)
        self._button(actions,"截图保存",self.save_snapshot).pack(side="left",padx=6)
        self._button(actions,"分析报告",self.open_report).pack(side="left",padx=6)
        self.toolbar = actions
        self.action_buttons = list(actions.winfo_children())
        for button in self.action_buttons: button.pack_forget()
        timeline_card=tk.Frame(left,bg=CARD,padx=18,pady=12); timeline_card.grid(row=2,column=0,sticky="ew")
        tk.Label(timeline_card,text="Emotion Timeline  ·  实时情绪时间轴",bg=CARD,fg=INK,font=("Microsoft YaHei UI",12,"bold")).pack(anchor="w")
        self.timeline=tk.Canvas(timeline_card,height=110,bg=CARD,highlightthickness=0); self.timeline.pack(fill="x")
        self.timeline.bind("<Configure>",lambda e:self.draw_timeline())
        self.status=tk.Label(left,text="",fg=MUTED,bg=BG,font=("Microsoft YaHei UI",9),anchor="w",wraplength=730,justify="left")
        self.status.grid(row=3,column=0,sticky="ew",pady=(10,15))
        right=tk.Frame(self.root,bg=BG,width=340); right.grid(row=1,column=1,sticky="ns",padx=(0,25),pady=(0,20))
        self.top_label=tk.Label(right,text="等待识别",bg=BG,fg=INK,font=("Microsoft YaHei UI",25,"bold")); self.top_label.pack(anchor="w")
        self.top_conf=tk.Label(right,text="等待识别",bg=BG,fg=MUTED,font=("Microsoft YaHei UI",10)); self.top_conf.pack(anchor="w",pady=(0,15))
        self.tabs=ttk.Notebook(right); self.tabs.pack(fill="both",expand=True)
        live=tk.Frame(self.tabs,bg=CARD,padx=18,pady=15); portrait=tk.Frame(self.tabs,bg=CARD,padx=18,pady=15)
        self.tabs.add(live,text="实时识别"); self.tabs.add(portrait,text="情绪画像")
        self.bars_frame=tk.Frame(live,bg=CARD); self.bars_frame.pack(fill="x"); self.rows=[]
        self.build_bars(ZH)

        self.meta=tk.Label(live,text="",bg=CARD,fg=MUTED,font=("Microsoft YaHei UI",10));self.meta.pack(anchor="w")
        self.portrait=tk.Canvas(portrait,width=300,height=220,bg=CARD,highlightthickness=0);self.portrait.pack()
        self.metrics=tk.Label(portrait,text="暂无记录",justify="left",bg=CARD,fg=INK,font=("Microsoft YaHei UI",10));self.metrics.pack(anchor="w",pady=12)
        self._button(portrait,"分析报告",self.open_report,True).pack(fill="x",pady=(0,12),before=self.portrait)

        self.draw_portrait()
        self._layout_job = None
        self.root.bind("<Configure>", self.schedule_layout)
        self.root.after(60, self.fit_layout)

    def schedule_layout(self,event):
        if event.widget is not self.root:return
        if self._layout_job is not None:self.root.after_cancel(self._layout_job)
        self._layout_job=self.root.after(100,self.fit_layout)

    def fit_layout(self):
        self._layout_job=None
        columns=3 if self.root.winfo_width()<1100 else 5
        for i,button in enumerate(self.action_buttons):
            button.grid(row=i//columns,column=i%columns,sticky="ew",padx=3,pady=3)
        for i in range(5):self.toolbar.columnconfigure(i,weight=1 if i<columns else 0)
        self.portrait.configure(height=175 if self.root.winfo_height()<740 else 245)
        self.draw_portrait()

    def build_bars(self,names):
        if self.rows:return
        for i,name in enumerate(ZH):
            row=tk.Frame(self.bars_frame,bg=CARD);row.pack(fill="x",pady=9)
            label=tk.Label(row,text=name,width=4,bg=CARD,fg=INK,font=("Microsoft YaHei UI",11));label.pack(side="left")
            bar=tk.Canvas(row,width=172,height=12,bg=CARD,highlightthickness=0);bar.pack(side="left",padx=8)
            pct=tk.Label(row,text="0%",width=5,bg=CARD,fg=MUTED,font=("Microsoft YaHei UI",10));pct.pack(side="left")
            self.rows.append((label,bar,pct,name))

    def ensure_model(self):
        if self.model is None:
            self.model=fer_core.EmotionModel(self.model_dir)
            if self.model.classes != CLASSES:
                self.model.close(); self.model=None
                raise ValueError("v2.1 模型类别顺序必须为 anger/disgust/fear/happiness/sadness/surprise/neutral；原 v2.0 模型请用 v2.0")
        if self.detector is None:self.detector=fer_core.FaceDetector(legacy.res_path("assets","face_detection_yunet_2023mar.onnx"))

    def change_preset(self,event=None):
        self.stop_camera()
        self.preset="fast" if self.preset_var.get().startswith("极速") else "balanced"
        self.model_dir=str(model_root()/self.preset)
        self.set_status("已切换模型，下次识别时加载 · " + self.preset_var.get())

    def choose_custom(self):
        folder=filedialog.askdirectory(title="选择含 emotion.onnx 和 config.json 的模型文件夹")
        if not folder:return
        try:
            cfg=json.loads((Path(folder)/"config.json").read_text(encoding="utf-8"))
            if cfg["classes"]!=CLASSES:raise ValueError("类别及顺序与 v2.1 不一致，请参照使用说明")
            if not (Path(folder)/cfg.get("model_file","emotion.onnx")).is_file():raise ValueError("缺少 ONNX 文件")
            self.stop_camera();self.model_dir=folder;self.preset_var.set("自定义模型");self.set_status("已选择自己的模型")
        except Exception as e:messagebox.showerror("无法使用此模型",str(e))

    def start_camera(self):
        super().start_camera()
        self.session=EmotionSession("camera",self.preset_var.get());self.saved_report=None
        self.snapshot=None;self.current_probs=None;self.draw_timeline();self.draw_portrait()

    def stop_camera(self,release=True):
        super().stop_camera(release)
        self.finish_session()

    def open_image(self):
        # The base picker is intentionally reused; cancel does not create a report.
        self.stop_camera()
        self.session=EmotionSession("photo",self.preset_var.get());self.saved_report=None
        self.snapshot=None;self.current_probs=None
        super().open_image()
        self.finish_session()

    def show_image(self,img):
        self.snapshot=img
        w=max(400,min(850,self.view.winfo_width()));h=max(240,min(560,self.view.winfo_height()))
        scale=min(w/img.width,h/img.height)
        small=img.resize((max(1,int(img.width*scale)),max(1,int(img.height*scale))),Image.Resampling.BILINEAR)
        self.photo=ImageTk.PhotoImage(small);self.view.config(image=self.photo,text="",width=1,height=1)

    def update_bars(self,probs):
        self.current_probs=None if probs is None else np.asarray(probs).copy()
        recorded = self.session.add(probs,force=self.session.mode=="photo") if self.session is not None else False
        top=int(np.argmax(probs)) if probs is not None else -1
        for i,(label,bar,pct,_) in enumerate(self.rows):
            value=float(probs[i]) if probs is not None else 0
            bar.delete("all");bar.create_rectangle(0,0,172,12,fill="#f0f1f7",outline="")
            if value>0:bar.create_rectangle(0,0,172*value,12,fill=COLORS[i],outline="")
            pct.config(text=f"{value:.0%}");label.config(fg=COLORS[i] if i==top else INK)
        self.top_label.config(text=ZH[top] if top>=0 else "未检测到人脸",fg=COLORS[top] if top>=0 else INK)
        self.top_conf.config(text=f"{CLASSES[top]} · 分类置信度 {probs[top]:.1%}" if top>=0 else "请正对镜头，保持光线充足")
        if recorded:self.draw_timeline();self.draw_portrait()

    def draw_timeline(self):
        if not hasattr(self,"timeline"):return
        c=self.timeline;c.delete("all");w=max(c.winfo_width(),400)
        samples=self.session.samples if self.session else []
        end=samples[-1]["t"] if samples else 0;start=max(0,end-90);span=max(10,end-start)
        for s in reversed(samples):
            if s["t"]<start:break
            x=15+(s["t"]-start)/span*(w-30)
            color=COLORS[int(np.argmax(s["p"]))] if s["p"] else "#dfe3eb"
            c.create_rectangle(x,12,x+max(2,.5/span*(w-30)),48,fill=color,outline="")
        c.create_text(15,63,text=f"{start:.0f}s",anchor="w",fill=MUTED)
        c.create_text(w-15,63,text=f"{end:.1f}s",anchor="e",fill=MUTED)
        for i,n in enumerate(ZH):
            x=15+i*(w-30)/7;c.create_oval(x,88,x+7,95,fill=COLORS[i],outline="");c.create_text(x+11,91,text=n,anchor="w",fill=MUTED)

    def draw_portrait(self):
        if not hasattr(self,"portrait"):return
        c=self.portrait;c.delete("all");s=self.session.summary() if self.session else None
        means=s["means"] if s else [0]*7
        radius=min(98,max(52,(int(c.cget("height"))-45)/2))
        center=int(c.cget("height"))/2
        def point(i,r):
            a=i*2*math.pi/7-math.pi/2;return (150+r*math.cos(a),center+r*math.sin(a))
        for level in [.25,.5,.75,1]:
            pts=[v for i in range(7) for v in point(i,radius*level)];c.create_polygon(pts,fill="",outline="#e7e8f1")
        for i,n in enumerate(ZH):
            c.create_line(150,center,*point(i,radius),fill="#e7e8f1");c.create_text(*point(i,radius+19),text=n,fill=MUTED)
        pts=[v for i,p in enumerate(means) for v in point(i,radius*max(p,.01))];c.create_polygon(pts,fill="#dfddf3",outline=ACCENT,width=2)
        if s and s["samples"]:
            stability=f'{s["stability"]:.1%}' if s["stability"] is not None else "样本不足"
            self.metrics.config(text=f'有效采样  {s["samples"]} 次\n观察时长  {s["duration"]:.1f} 秒\n平均分类置信度  {s["confidence"]:.1%}\n类别切换  {s["switches"]} 次\n相邻预测稳定度  {stability}')
        else:
            self.metrics.config(text="暂无记录")

    def finish_session(self):
        if self.session is None or not self.session.summary()["samples"] or self.saved_report:return
        try:
            folder=output_root()/"reports"/(datetime.now().strftime("%Y%m%d-%H%M%S-%f"));folder.mkdir(parents=True)
            (folder/"report.html").write_text(self.session.html_report(),encoding="utf-8")
            (folder/"data.json").write_text(json.dumps(self.session.payload(),ensure_ascii=False,indent=2),encoding="utf-8")
            self.make_result_image().save(folder/"portrait.png")
            self.saved_report=folder/"report.html"
            self.tabs.select(1);self.draw_portrait();self.set_status(f"报告已自动生成：{self.saved_report}")
        except Exception as e:self.set_status(f"报告保存失败：{e}")

    def make_result_image(self):
        img=Image.new("RGB",(1080,1000),BG);d=ImageDraw.Draw(img)
        font=legacy.load_font(22);big=legacy.load_font(36);small=legacy.load_font(17)
        d.text((40,28),"灵犀EmoNexus",font=big,fill=INK)
        d.text((40,80),datetime.now().strftime("%Y-%m-%d %H:%M:%S")+"  /  本机识别",font=small,fill=MUTED)
        if self.snapshot:
            frame=self.snapshot.copy();frame.thumbnail((660,460));img.paste(frame,(40+(660-frame.width)//2,125+(460-frame.height)//2))
        s=self.session.summary() if self.session else None
        values=self.current_probs if self.current_probs is not None else (s["means"] if s else [0]*7)
        for i,p in enumerate(values):
            y=145+i*60;d.text((735,y),ZH[i]+f"  {p:.1%}",font=font,fill=INK)
            d.rounded_rectangle((735,y+35,1030,y+45),radius=5,fill="#e4e5ef")
            if p>0:d.rounded_rectangle((735,y+35,735+295*max(float(p),.005),y+45),radius=5,fill=COLORS[i])
        d.text((40,615),"Emotion Timeline · 情绪时间轴",font=font,fill=INK)
        if self.session and self.session.samples:
            total=max(1,self.session.samples[-1]["t"])
            for sample in self.session.samples:
                x=40+sample["t"]/total*990;p=sample["p"];color=COLORS[int(np.argmax(p))] if p else "#dfe3eb"
                d.rectangle((x,665,min(1040,x+max(1,.5/total*990)),715),fill=color)
        for i,n in enumerate(ZH):d.text((40+i*142,735),n,font=small,fill=COLORS[i])
        if s:d.text((40,805),f'有效采样 {s["samples"]} 次   |   时长 {s["duration"]:.1f} 秒   |   平均置信度 {s["confidence"]:.1%}',font=font,fill=INK)


        return img

    def save_snapshot(self):
        if self.snapshot is None:self.set_status("暂无画面");return
        try:
            folder=output_root()/"screenshots";folder.mkdir(parents=True,exist_ok=True)
            path=folder/(datetime.now().strftime("EmoNexus-%Y%m%d-%H%M%S-%f")+".png")
            self.make_result_image().save(path);self.set_status(f"截图已保存：{path}")
        except Exception as e:self.set_status(f"截图保存失败：{e}")

    def open_report(self):
        if self.running:self.stop_camera()
        self.finish_session()
        if self.saved_report:webbrowser.open(self.saved_report.as_uri())
        else:self.set_status("暂无记录")

def selftest(out):
    lines=[]
    try:
        for key in ["balanced","fast"]:
            m=fer_core.EmotionModel(str(model_root()/key),prefer_gpu=False)
            p=m.predict(np.full((480,640,3),128,np.uint8),(160,100,230,230))
            assert m.classes==CLASSES and len(p)==7 and np.isfinite(p).all() and abs(p.sum()-1)<1e-4
            lines.append(f"{key}: PASS {m.inputs} {np.round(p,4).tolist()}");m.close()
        fer_core.FaceDetector(legacy.res_path("assets","face_detection_yunet_2023mar.onnx")).detect(np.zeros((480,640,3),np.uint8))
        session=EmotionSession("test","balanced");session.add([0,0,0,1,0,0,0],0,True)
        assert session.summary()["dominant"]=="happiness" and "<html" in session.html_report()
        lines.append("SELFTEST OK")
    except Exception:
        import traceback;lines.append(traceback.format_exc());lines.append("SELFTEST FAILED")
    Path(out).write_text("\n".join(lines),encoding="utf-8")
    return 0 if lines[-1]=="SELFTEST OK" else 1

def ui_smoke(folder):
    """Exercise actual Tk widgets and export paths using clearly marked synthetic data."""
    from PIL import ImageGrab
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    root=tk.Tk();app=App(root);root.update()
    app.session=EmotionSession("test","界面自检 · 合成数据")
    sample=Image.new("RGB",(640,480),"#e6e7f1")
    ImageDraw.Draw(sample).text((70,200),"UI TEST / SYNTHETIC DATA",font=legacy.load_font(24),fill=INK)
    app.show_image(sample)
    for i in range(20):
        p=np.array([.04,.03,.03,.70,.04,.08,.08]) if i<12 else np.array([.04,.03,.03,.10,.04,.08,.68])
        app.session.add(p,i*.5,True)
    app.update_bars(np.array([.04,.03,.03,.70,.04,.08,.08]));root.update()
    assert app.top_label.cget("text")=="开心"
    app.tabs.select(1);root.update()
    for width,height in [(800,600),(960,680),(1200,880)]:
        root.geometry(f"{width}x{height}+20+20");root.update();app.fit_layout();root.update()
        for button in app.action_buttons:
            assert button.winfo_x()+button.winfo_width()<=app.toolbar.winfo_width()+1
            assert button.winfo_y()+button.winfo_height()<=app.toolbar.winfo_height()+1
    root.geometry("960x680+20+20");root.update();app.fit_layout();root.update()
    app.make_result_image().save(folder/"synthetic-portrait.png")
    (folder/"synthetic-report.html").write_text(app.session.html_report(),encoding="utf-8")
    (folder/"synthetic-data.json").write_text(json.dumps(app.session.payload(),ensure_ascii=False),encoding="utf-8")
    ImageGrab.grab(bbox=(root.winfo_rootx(),root.winfo_rooty(),root.winfo_rootx()+root.winfo_width(),root.winfo_rooty()+root.winfo_height())).save(folder/"windows-ui.png")
    app.session=None;root.destroy()
    print("UI SMOKE OK")

if __name__=="__main__":
    if len(sys.argv)>=3 and sys.argv[1]=="--selftest":sys.exit(selftest(sys.argv[2]))
    if len(sys.argv)>=3 and sys.argv[1]=="--ui-smoke":ui_smoke(sys.argv[2]);sys.exit(0)
    root=tk.Tk()
    try:root.iconbitmap(default=legacy.res_path("assets","icon.ico"))
    except Exception:pass
    try:App(root);root.mainloop()
    except Exception as e:messagebox.showerror("EmoNexus 无法启动",str(e));sys.exit(1)
