"""灵犀 EmoNexus 4.0 · Windows (one model: the 3.1 fast MobileFaceNet, byte-identical) + experimental 运动解释层

Large camera view (results never cover it: only a thin face box and a tiny tag), stabilised labels with a
confidence gate and a 平静 state, live timeline, 7-axis portrait, Chinese summary, watermarked snapshots in
Pictures\\EmoNexus, session history, settings (camera, fps, smoothing, multi-face, theme) and dark mode.
Camera and model memory are released on stop / close.
"""
import json
import math
import os
import sys
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

import fer_core
import motion_layer as ML
from emotion_session import (CLASSES, COLORS, EMOJI, N, NEUTRAL, ZH, EmotionSession, Stabilizer, friendly, headline)

VERSION = "4.0"
MODEL_PRESET = "fast"   # 4.0 ships exactly one model (unchanged since 3.1)
ECO_FPS = 5            # power saving: same model, lower inference frequency
FONT = "Microsoft YaHei UI"
THEMES = {
    "light": dict(bg="#f4f5fb", card="#ffffff", card2="#eceefa", ink="#262b45", muted="#7f86a0", line="#e3e5f0",
                  accent="#6366d9", accent_fg="#ffffff", stage="#e7e9f4", stop="#e5737a", soft="#e6e7fa"),
    "dark": dict(bg="#12131c", card="#1c1e2b", card2="#262839", ink="#eceefb", muted="#9aa0bd", line="#2d3044",
                 accent="#8b8ff0", accent_fg="#12131c", stage="#0b0c12", stop="#e5737a", soft="#2a2c4a"),
}
FPS_CHOICES = [10, 15, 20, 30]
SMOOTH_CHOICES = {"灵敏": 0.6, "标准": 1.0, "平稳": 1.6}


def app_dir():
    return Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent


def res_path(*p):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, *p)


def model_root():
    here = app_dir()
    for folder in [here / "model", here.parent / "v40" / "model", here.parent / "v33" / "model", here.parent / "v32" / "model"]:
        if (folder / MODEL_PRESET / "config.json").is_file():
            return folder
    raise FileNotFoundError("缺少 model 文件夹，请完整解压安装包")


def keep_display_awake(on):
    """Keep the screen on while recognising (Windows only); always safe to call."""
    if os.name != "nt":
        return
    try:
        import ctypes
        flags = 0x80000000 | (0x00000002 | 0x00000001 if on else 0)  # ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def documents_root():
    folder = Path.home() / "Documents" / "EmoNexus"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def pictures_root():
    folder = Path.home() / "Pictures" / "EmoNexus"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def settings_path():
    base = Path(os.environ.get("APPDATA", Path.home())) / "EmoNexus"
    base.mkdir(parents=True, exist_ok=True)
    return base / "settings.json"


def system_dark():
    if os.name != "nt":
        return False
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
        return winreg.QueryValueEx(key, "AppsUseLightTheme")[0] == 0
    except Exception:
        return False


def load_font(size, bold=False):
    names = ("C:/Windows/Fonts/msyhbd.ttc",) if bold else ()
    for f in names + ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                      "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                      "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/PingFang.ttc"):
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                pass
    return ImageFont.load_default()


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def open_capture(idx):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for be in backends:
        cap = cv2.VideoCapture(idx, be)
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok, _ = cap.read()
            if ok:
                return cap
        if cap is not None:
            cap.release()
    return None


class PillButton(tk.Canvas):
    """Responsive pill controls with mouse, focus and keyboard activation."""
    def __init__(self,parent,text,command,bg,fg,font,padx=14,pady=8,width=None):
        import tkinter.font as tkfont
        self.options=dict(text=text,command=command,bg=bg,fg=fg,font=font,state="normal")
        f=tkfont.Font(font=font)
        natural=f.measure(text)+padx*2
        super().__init__(parent,width=width or natural,height=40,bg=parent.cget("bg"),bd=0,highlightthickness=0,takefocus=True,cursor="hand2")
        self.bind("<Configure>",lambda e:self.draw())
        self.bind("<ButtonRelease-1>",lambda e:self.invoke())
        self.bind("<Return>",lambda e:self.invoke())
        self.bind("<space>",lambda e:self.invoke())
        self.bind("<FocusIn>",lambda e:self.draw())
        self.bind("<FocusOut>",lambda e:self.draw())
    def invoke(self):
        if self.options["state"]!="disabled":self.options["command"]()
    def cget(self,key):
        return self.options[key] if key in self.options else super().cget(key)
    def configure(self,cnf=None,**kw):
        if isinstance(cnf,dict):kw.update(cnf)
        if not kw:return super().configure(cnf)
        for key in list(kw):
            if key in self.options:self.options[key]=kw.pop(key)
        if kw:super().configure(**kw)
        self.draw()
    config=configure
    def draw(self):
        self.delete("all");w=max(2,self.winfo_width());h=max(2,self.winfo_height());r=min(14,h/2)
        pts=[r,1,w-r,1,w-1,1,w-1,r,w-1,h-r,w-1,h-1,w-r,h-1,r,h-1,1,h-1,1,h-r,1,r,1,1]
        self.create_polygon(pts,smooth=True,fill=self.options["bg"],outline="#a79bff" if self.focus_get()==self else "",width=2)
        self.create_text(w/2,h/2,text=self.options["text"],font=self.options["font"],fill="#aaa" if self.options["state"]=="disabled" else self.options["fg"])

def rounded_points(x0, y0, x1, y1, r):
    return [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]


class RoundCard(tk.Canvas):
    """3.3: a card with real rounded corners; put widgets in .body."""
    def __init__(self, parent, bg, fill, radius=18, pad=14, height=None):
        super().__init__(parent, bg=bg, highlightthickness=0, bd=0, **({"height": height} if height else {}))
        self.fill, self.radius, self.pad = fill, radius, pad
        self.body = tk.Frame(self, bg=fill)
        self._win = self.create_window(pad, pad, window=self.body, anchor="nw")
        self.bind("<Configure>", self._draw)
    def _draw(self, event=None):
        w, h = max(self.winfo_width(), 4), max(self.winfo_height(), 4)
        self.delete("bgshape")
        self.create_polygon(rounded_points(0, 0, w - 1, h - 1, self.radius), smooth=True, fill=self.fill, outline="", tags="bgshape")
        self.tag_lower("bgshape")
        self.itemconfigure(self._win, width=max(1, w - 2 * self.pad), height=max(1, h - 2 * self.pad))


class Segmented(tk.Frame):
    """3.3: Apple-style segmented control used for the side panel tabs (replaces the default notebook)."""
    def __init__(self, parent, c, labels, on_change):
        super().__init__(parent, bg=c["card2"], padx=3, pady=3)
        self.c, self.on_change, self.items, self.current = c, on_change, [], 0
        for i, text in enumerate(labels):
            b = tk.Label(self, text=text, font=(FONT, 10), padx=10, pady=5, cursor="hand2")
            b.pack(side="left", expand=True, fill="x", padx=1)
            b.bind("<Button-1>", lambda e, k=i: self.select(k))
            self.items.append(b)
        self.paint()
    def paint(self):
        c = self.c
        for i, b in enumerate(self.items):
            on = i == self.current
            b.config(bg=c["card"] if on else c["card2"], fg=c["ink"] if on else c["muted"], font=(FONT, 10, "bold" if on else "normal"))
    def select(self, i):
        self.current = i
        self.paint()
        self.on_change(i)


class App:
    def __init__(self, root):
        self.root = root
        self.settings = dict(camera=0, fps=15, smooth="标准", multi=False, theme="system", keep_awake=True, motion=True)
        try:
            self.settings.update(json.loads(settings_path().read_text(encoding="utf-8")))
        except Exception:
            pass
        # 3.1 users who chose 省电 keep low-frequency recognition; the model itself is always the fast one now.
        if "eco" not in self.settings:
            self.settings["eco"] = self.settings.get("preset") == "fast"
        self.settings.pop("preset", None)
        self.model = self.detector = None
        self.model_dir = str(model_root() / MODEL_PRESET)
        self.cfg = json.loads((Path(self.model_dir) / "config.json").read_text(encoding="utf-8"))
        self.lock = threading.Lock()
        self.thread = None
        self.running = False
        self.latest = None
        self.msg = None
        self.session = None
        self.saved_report = None
        self.frame = None          # last RGB frame (numpy)
        self.faces_view = []       # [(box, index, state, probs)]
        self.current = (-1, "none", None)
        self.motion = None         # latest 运动解释层 result for the main face (or None)
        self.photo_mode = False
        self.photo = None
        self._layout_job = None
        self.session_limit = 0
        self.session_title = "日常观察"
        self.deadline = 0
        root.bind("<space>",lambda e:self.toggle_camera() if e.widget==root else None)
        root.bind("<Control-m>",lambda e:self.mark_moment())
        root.bind("<Control-s>",lambda e:self.save_snapshot())
        root.title("灵犀EmoNexus")
        root.minsize(900, 600)
        w = min(1360, max(900, root.winfo_screenwidth() - 80))
        h = min(900, max(600, root.winfo_screenheight() - 110))
        root.geometry(f"{w}x{h}+30+20")
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.build_ui()
        self.root.after(30, self.ui_tick)

    # ------------------------------------------------------------------ theme / layout
    @property
    def dark(self):
        t = self.settings.get("theme", "system")
        return system_dark() if t == "system" else t == "dark"

    def save_settings(self):
        try:
            settings_path().write_text(json.dumps(self.settings, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:
            pass

    def button(self, parent, text, cmd, kind="normal", width=None):
        c = self.c
        bg = {"primary": c["accent"], "stop": c["stop"]}.get(kind, c["card2"])
        fg = c["accent_fg"] if kind == "primary" else ("#ffffff" if kind == "stop" else c["ink"])
        b = PillButton(parent,text,cmd,bg,fg,(FONT,10,"bold" if kind!="normal" else "normal"),width=width)
        b.bind("<Enter>",lambda e:b.config(bg=c["accent"],fg=c["accent_fg"]) if b.cget("state")!="disabled" else None)
        b.bind("<Leave>",lambda e:b.config(bg=bg,fg=fg))
        return b

    def build_ui(self):
        for child in self.root.winfo_children():
            child.destroy()
        self.c = c = THEMES["dark" if self.dark else "light"]
        r = self.root
        r.configure(bg=c["bg"])
        r.grid_columnconfigure(0, weight=1)
        r.grid_columnconfigure(1, weight=0, minsize=330)
        r.grid_rowconfigure(1, weight=1)
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("E.TNotebook", background=c["bg"], borderwidth=0, tabmargins=0, bordercolor=c["bg"],
                        lightcolor=c["bg"], darkcolor=c["bg"])
        style.configure("E.TNotebook.Tab", padding=(16, 7), background=c["card2"], foreground=c["muted"], borderwidth=0,
                        font=(FONT, 10), bordercolor=c["bg"], lightcolor=c["card2"], darkcolor=c["card2"], focuscolor=c["card"])
        style.map("E.TNotebook.Tab", background=[("selected", c["card"])], foreground=[("selected", c["ink"])],
                  lightcolor=[("selected", c["card"])], darkcolor=[("selected", c["card"])])
        style.configure("E.TCombobox", fieldbackground=c["card"], background=c["card2"], foreground=c["ink"])

        header = tk.Frame(r, bg=c["bg"])
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=22, pady=(14, 8))
        self.logo = None
        try:
            icon = Image.open(res_path("assets", "icon.png")).resize((34, 34), Image.Resampling.LANCZOS)
            self.logo = ImageTk.PhotoImage(icon)
            tk.Label(header, image=self.logo, bg=c["bg"]).pack(side="left", padx=(0, 10))
        except Exception:
            pass
        tk.Label(header, text="灵犀", font=(FONT, 22, "bold"), fg=c["ink"], bg=c["bg"]).pack(side="left")
        tk.Label(header, text="  EmoNexus", font=(FONT, 10), fg=c["muted"], bg=c["bg"]).pack(side="left", pady=(8, 0))
        self.button(header, "设置", self.open_settings).pack(side="right", padx=(6, 0))
        self.button(header, "历史", self.open_history).pack(side="right", padx=(6, 0))
        self.button(header, "深色" if not self.dark else "浅色", self.toggle_theme).pack(side="right", padx=(6, 0))
        seg = tk.Frame(header, bg=c["card2"])
        seg.pack(side="right", padx=8)
        self.seg_buttons = {}
        for key, label in ((False, "极速"), (True, "省电")):
            b = tk.Label(seg, text=label, font=(FONT, 10), padx=14, pady=5, cursor="hand2")
            b.pack(side="left", padx=2, pady=2)
            b.bind("<Button-1>", lambda e, k=key: self.set_eco(k))
            self.seg_buttons[key] = b
        self.paint_segments()

        left = tk.Frame(r, bg=c["bg"])
        left.grid(row=1, column=0, sticky="nsew", padx=(22, 12), pady=(0, 10))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)
        self.stage = tk.Canvas(left, bg=c["stage"], highlightthickness=0, bd=0)
        self.stage.grid(row=0, column=0, sticky="nsew")
        self.stage.bind("<Configure>", lambda e: self.redraw_stage())

        card = RoundCard(left, c["bg"], c["card"], radius=18, pad=12, height=150 if self.settings.get("motion", True) else 96)
        card.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        bar = card.body
        bar.grid_columnconfigure(1, weight=1)
        self.dot = tk.Canvas(bar, width=52, height=52, bg=c["card"], highlightthickness=0)
        self.dot.grid(row=0, column=0, rowspan=3, padx=(0, 12))
        self.head = tk.Label(bar, text="准备就绪", font=(FONT, 17, "bold"), fg=c["ink"], bg=c["card"], anchor="w")
        self.head.grid(row=0, column=1, sticky="w")
        self.sub = tk.Label(bar, text="开启摄像头或选择一张照片", font=(FONT, 9), fg=c["muted"], bg=c["card"], anchor="w")
        self.sub.grid(row=1, column=1, sticky="w")
        self.conf_bar = tk.Canvas(bar, height=6, bg=c["card"], highlightthickness=0)
        self.conf_bar.grid(row=2, column=1, sticky="ew", pady=(4, 0), padx=(0, 16))
        self.conf_state = (0.0, c["line"])
        self.conf_bar.bind("<Configure>", lambda e: self.draw_conf(*self.conf_state))
        self.chip = tk.Label(bar, text="", font=(FONT, 9), fg=c["muted"], bg=c["card2"], padx=10, pady=3)
        self.fps_label = tk.Label(bar, text="", font=(FONT, 9), fg=c["muted"], bg=c["card"])
        self.fps_label.grid(row=0, column=3, rowspan=3, padx=(0, 12))
        self.conf = tk.Label(bar, text="", font=(FONT, 20, "bold"), fg=c["ink"], bg=c["card"], width=4, anchor="e")
        self.conf.grid(row=0, column=4, rowspan=3)
        # 4.0 运动解释层（实验）: 眉/眼/鼻颊/嘴 bars + 判断依据, inside the result card (below the camera, never over it)
        self.motion_bars = tk.Canvas(bar, height=16, bg=c["card"], highlightthickness=0)
        self.motion_basis = tk.Label(bar, text="运动解释（实验）：开始识别后显示眉、眼、鼻颊、嘴的局部运动", font=(FONT, 9), fg=c["muted"],
                                     bg=c["card"], anchor="w", justify="left")
        if self.settings.get("motion", True):
            self.motion_bars.grid(row=3, column=0, columnspan=5, sticky="ew", pady=(8, 0))
            self.motion_basis.grid(row=4, column=0, columnspan=5, sticky="ew", pady=(3, 0))
        self.motion_bars.bind("<Configure>", lambda e: self.draw_motion())

        tools = tk.Frame(left, bg=c["bg"])
        tools.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self.btn_start = self.button(tools, "开启摄像头", self.toggle_camera, "primary")
        self.btn_switch = self.button(tools, "切换镜头", self.switch_camera)
        self.btn_photo = self.button(tools, "选择照片", self.open_image)
        self.btn_shot = self.button(tools, "截图保存", self.save_snapshot)
        self.btn_report = self.button(tools, "分析报告", self.open_report)
        self.tool_buttons = [self.btn_start, self.btn_switch, self.btn_photo, self.btn_shot, self.btn_report]
        for i, b in enumerate(self.tool_buttons):
            b.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0))
            tools.grid_columnconfigure(i, weight=1)
        self.toolbar = tools
        self.status = tk.Label(left, text="", font=(FONT, 9), fg=c["muted"], bg=c["bg"], anchor="w")
        self.status.grid(row=3, column=0, sticky="ew", pady=(6, 0), padx=4)

        right = tk.Frame(r, bg=c["bg"], width=330)
        right.grid(row=1, column=1, sticky="nsew", padx=(0, 22), pady=(0, 16))
        right.grid_propagate(False)
        right.grid_rowconfigure(0, weight=0)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)
        holder = RoundCard(right, c["bg"], c["card"], radius=20, pad=16)
        holder.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        live = tk.Frame(holder.body, bg=c["card"])
        timeline = tk.Frame(holder.body, bg=c["card"])
        portrait = tk.Frame(holder.body, bg=c["card"])
        review = tk.Frame(holder.body, bg=c["card"])
        self.tab_frames = [live, timeline, portrait, review]
        def show(i):
            for j, f in enumerate(self.tab_frames):
                if j == i:
                    f.pack(fill="both", expand=True)
                else:
                    f.pack_forget()
            if i == 1:
                self.root.after(10, self.draw_timeline)
            if i == 2:
                self.root.after(10, self.draw_portrait)
        self.tabs = Segmented(right, c, ["实时", "时间轴", "洞察", "回顾"], show)
        self.tabs.grid(row=0, column=0, sticky="ew")
        show(0)
        tk.Label(review,text="回顾",font=(FONT,9,"bold"),fg=c["accent"],bg=c["card"]).pack(anchor="w")
        tk.Label(review,text="每一次，值得回看",font=(FONT,16,"bold"),fg=c["ink"],bg=c["card"]).pack(anchor="w",pady=(2,14))
        self.archive_summary=tk.Label(review,text="",font=(FONT,11),fg=c["muted"],bg=c["card"],justify="left",wraplength=280)
        self.archive_summary.pack(anchor="w",pady=(0,18))
        self.button(review,"历史与对比",self.open_history,"primary").pack(fill="x",pady=5)
        self.button(review,"回看本次时间轴",self.open_report).pack(fill="x",pady=5)
        self.button(review,"导出时间轴 CSV",self.export_csv).pack(fill="x",pady=5)
        self.refresh_archive()
        hd = tk.Frame(live, bg=c["card"]); hd.pack(fill="x", pady=(0, 6))
        tk.Label(hd, text="表情分布", font=(FONT, 12, "bold"), fg=c["ink"], bg=c["card"]).pack(side="left")
        tk.Label(hd, text="七类 · 实时", font=(FONT, 8), fg=c["muted"], bg=c["card2"], padx=8, pady=1).pack(side="right")
        self.rows = []
        for i in range(N):
            row = tk.Frame(live, bg=c["card"])
            row.pack(fill="x", pady=4)
            sw = tk.Canvas(row, width=10, height=10, bg=c["card"], highlightthickness=0)
            sw.create_oval(1, 1, 9, 9, fill=COLORS[i], outline="")
            sw.pack(side="left", padx=(0, 6))
            lab = tk.Label(row, text=ZH[i], width=4, anchor="w", font=(FONT, 10), fg=c["muted"], bg=c["card"])
            lab.pack(side="left")
            pct = tk.Label(row, text="0%", width=5, anchor="e", font=(FONT, 10), fg=c["muted"], bg=c["card"])
            pct.pack(side="right")
            cv = tk.Canvas(row, height=8, bg=c["card"], highlightthickness=0)
            cv.pack(side="left", fill="x", expand=True, padx=8)
            self.rows.append(dict(label=lab, bar=cv, pct=pct, value=0.0, target=0.0))
        self.meta = tk.Label(live, text="", font=(FONT, 9), fg=c["muted"], bg=c["card"], justify="left", wraplength=280)
        self.meta.pack(anchor="w", pady=(10, 0))
        options=tk.Frame(live,bg=c["card"]);options.pack(fill="x",pady=(12,0))
        self.button(options,"观察方式",self.choose_session).pack(side="left",expand=True,fill="x")
        self.button(options,"＋ 标记",self.mark_moment).pack(side="left",expand=True,fill="x",padx=(6,0))
        self.session_badge=tk.Label(live,text=self.session_title,font=(FONT,10,"bold"),fg=c["accent"],bg=c["soft"],padx=10,pady=3)
        self.session_badge.pack(anchor="w",pady=(12,0))
        self.motion_map = None
        if self.settings.get("motion", True):
            mh = tk.Frame(live, bg=c["card"]); mh.pack(fill="x", pady=(8, 0))
            tk.Label(mh, text="局部运动 · 12 区", font=(FONT, 11, "bold"), fg=c["ink"], bg=c["card"]).pack(side="left")
            tk.Label(mh, text="实验", font=(FONT, 8), fg=c["muted"], bg=c["card2"], padx=8, pady=1).pack(side="right")
            self.motion_map = tk.Canvas(live, height=124, bg=c["card"], highlightthickness=0)
            self.motion_map.pack(fill="x", pady=(4, 0))
            self.motion_map.bind("<Configure>", lambda e: self.draw_motion_map())
        tk.Label(timeline, text="实时情绪时间轴", font=(FONT, 12, "bold"), fg=c["ink"], bg=c["card"]).pack(anchor="w")
        tk.Label(timeline, text="最近 90 秒", font=(FONT, 9), fg=c["muted"], bg=c["card"]).pack(anchor="w")
        self.timeline = tk.Canvas(timeline, height=260, bg=c["card"], highlightthickness=0)
        self.timeline.pack(fill="both", expand=True, pady=8)
        self.timeline.bind("<Configure>", lambda e: self.draw_timeline())
        self.button(timeline,"拖动回看完整时间轴 ↗",self.open_report,"primary").pack(fill="x",pady=8)
        tk.Label(portrait, text="本次情绪画像", font=(FONT, 12, "bold"), fg=c["ink"], bg=c["card"]).pack(anchor="w")
        self.portrait = tk.Canvas(portrait, height=230, bg=c["card"], highlightthickness=0)
        self.portrait.pack(fill="x", pady=4)
        self.portrait.bind("<Configure>", lambda e: self.draw_portrait())
        self.metrics = tk.Label(portrait, text="暂无记录", font=(FONT, 9), fg=c["ink"], bg=c["card"], justify="left", wraplength=290, anchor="w")
        self.metrics.pack(fill="x", anchor="w")
        self.button(portrait, "打开完整报告", self.open_report, "primary").pack(fill="x", pady=(10, 0))
        self.root.bind("<Configure>", self.schedule_layout)
        self.set_running_ui(self.running)
        self.render_result()
        self.draw_timeline()
        self.draw_portrait()
        self.redraw_stage()

    def paint_segments(self):
        c = self.c
        for key, b in self.seg_buttons.items():
            on = bool(self.settings.get("eco")) == key
            b.config(bg=c["card"] if on else c["card2"], fg=c["accent"] if on else c["muted"], font=(FONT, 10, "bold" if on else "normal"))

    def schedule_layout(self, event):
        if event.widget is not self.root:
            return
        if self._layout_job is not None:
            self.root.after_cancel(self._layout_job)
        self._layout_job = self.root.after(120, self.fit_layout)

    def fit_layout(self):
        self._layout_job = None
        narrow = self.root.winfo_width() < 1080
        labels = ["开启摄像头" if not self.running else "停止", "切换镜头", "选择照片", "截图保存", "分析报告"]
        short = ["开始" if not self.running else "停止", "镜头", "照片", "截图", "报告"]
        for b, a, s in zip(self.tool_buttons, labels, short):
            b.config(text=s if narrow else a)

    def toggle_theme(self):
        self.settings["theme"] = "light" if self.dark else "dark"
        self.save_settings()
        self.build_ui()

    def set_status(self, text):
        self.status.config(text=text)

    def set_running_ui(self, running):
        c = self.c
        self.btn_start.config(text="停止" if running else "开启摄像头", bg=c["stop"] if running else c["accent"],
                              fg="#ffffff" if running else c["accent_fg"])
        self.btn_switch.config(state="normal" if running else "disabled")

    # ------------------------------------------------------------------ model
    def ensure_model(self):
        if self.model is None:
            m = fer_core.EmotionModel(self.model_dir)
            if m.classes != CLASSES:
                m.close()
                raise ValueError("模型类别及顺序必须为 " + "/".join(CLASSES))
            self.model = m
        if self.detector is None:
            self.detector = fer_core.FaceDetector(res_path("assets", "face_detection_yunet_2023mar.onnx"))

    def release_model(self):
        if self.model is not None:
            self.model.close()
        self.model = None
        self.detector = None

    def make_stabilizer(self):
        return Stabilizer.from_config(self.cfg, SMOOTH_CHOICES.get(self.settings.get("smooth"), 1.0))

    def set_eco(self, on):
        """Power saving keeps the same model and only lowers how often it runs (applies immediately)."""
        self.settings["eco"] = bool(on)
        self.save_settings()
        self.paint_segments()
        fps = int(self.settings.get("fps", 15))
        self.set_status(f"已开启省电 · 同一模型，每秒最多识别 {ECO_FPS} 次" if on else f"极速 · 每秒最多识别 {fps} 次")

    def model_name(self):
        return "极速模型 · 省电" if self.settings.get("eco") else "极速模型"

    # ------------------------------------------------------------------ camera
    def toggle_camera(self):
        if self.running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        self.stop_camera(release=False)
        self.session = EmotionSession("camera", self.model_name())
        self.session.title=self.session_title
        self.deadline=time.monotonic()+self.session_limit if self.session_limit else 0
        self.saved_report = None
        self.frame = None
        self.faces_view = []
        self.current = (-1, "none", None)
        self.motion, self.photo_mode = None, False
        with self.lock:
            self.latest, self.msg = None, None
        self.running = True
        self.set_running_ui(True)
        self.fit_layout()
        self.set_status("正在加载模型并打开摄像头…")
        self.session_started = time.monotonic()
        keep_display_awake(bool(self.settings.get("keep_awake", True)))
        self.thread = threading.Thread(target=self.worker, args=(int(self.settings.get("camera", 0)),), daemon=True)
        self.thread.start()

    def stop_camera(self, release=True):
        was = self.running
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=3)
            self.thread = None
        with self.lock:
            self.latest = None
        keep_display_awake(False)
        if release:
            self.release_model()
        if hasattr(self, "btn_start"):
            self.set_running_ui(False)
            self.fit_layout()
        if was:
            self.finish_session()
            self.set_status("已停止")

    def switch_camera(self):
        self.settings["camera"] = (int(self.settings.get("camera", 0)) + 1) % 4
        self.save_settings()
        self.start_camera()

    def worker(self, idx):
        try:
            self.ensure_model()
        except Exception as e:
            self.post_msg(f"模型加载失败：{e}", True)
            return
        cap = open_capture(idx)
        if cap is None and idx != 0:
            idx = 0
            self.settings["camera"] = 0
            cap = open_capture(0)
        if cap is None:
            self.post_msg("无法打开摄像头（请检查是否被其他程序占用，或在 Windows 设置中允许桌面应用访问相机）", True)
            return
        self.post_msg(f"摄像头 {idx} · 推理 {self.model.provider.replace('ExecutionProvider', '')} · {self.model_name()}", False)
        stabs = [self.make_stabilizer() for _ in range(3)]
        explainer = ML.MotionExplainer()
        last_centers = []
        fps, last = 0.0, time.perf_counter()
        try:
            while self.running:
                period = 1.0 / (ECO_FPS if self.settings.get("eco") else max(5, int(self.settings.get("fps", 15))))
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                frame = cv2.flip(frame, 1)
                faces = self.detector.detect(frame)
                faces = faces[: (3 if self.settings.get("multi") else 1)]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                t_model = time.perf_counter()
                # keep each stabiliser attached to the nearest face from the previous frame
                centers = [(f[0] + f[2] / 2, f[1] + f[3] / 2) for f in faces]
                order = list(range(len(faces)))
                if last_centers and len(faces) > 1:
                    order.sort(key=lambda i: min(math.dist(centers[i], c) for c in last_centers))
                view = []
                for slot, i in enumerate(order):
                    p = self.model.predict(rgb, faces[i])
                    k, state, sp = stabs[slot].update(p)
                    view.append((faces[i], k, state, sp))
                for slot in range(len(order), 3):
                    stabs[slot].update(None)
                last_centers = [centers[i] for i in order]
                model_ms = (time.perf_counter() - t_model) * 1000
                motion, motion_ms = None, None
                if self.settings.get("motion", True) and view:
                    tm = time.perf_counter()
                    box = view[0][0]
                    if len(box) > 5:
                        pts = np.asarray(box[5], np.float32).reshape(-1, 2)
                        e1, e2 = pts[0], pts[1]
                    else:
                        e1, e2 = ML.eyes_from_box(box)
                    motion = explainer.update(ML.sample_patch(frame, e1, e2), time.monotonic())
                    motion_ms = (time.perf_counter() - tm) * 1000
                else:
                    explainer.reset()
                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(1e-3, now - last) if fps else 1 / max(1e-3, now - last)
                last = now
                main = view[0] if view else (None, -1, "none", None)
                with self.lock:
                    if self.running:
                        self.latest = (rgb, view, (main[1], main[2], main[3]), f"{fps:.0f} fps · 模型 {model_ms:.0f} ms · {len(faces)} 张人脸"
                                       + (f" · 运动 {motion_ms:.1f} ms" if motion_ms is not None else ""), stabs[0].switches, motion)
                dt = time.perf_counter() - t0
                if dt < period:
                    time.sleep(period - dt)
        except Exception as e:
            if self.running:
                self.post_msg(f"运行出错：{e}", True)
        finally:
            cap.release()

    def post_msg(self, text, error):
        with self.lock:
            self.msg = (text, error)

    def ui_tick(self):
        with self.lock:
            item, self.latest = self.latest, None
            msg, self.msg = self.msg, None
        if msg is not None:
            text, error = msg
            self.set_status(text)
            if error:
                self.running = False
                self.set_running_ui(False)
        if item is not None and self.running:
            rgb, view, current, info, flips, motion = item
            self.frame, self.faces_view, self.current, self.motion, self.photo_mode = rgb, view, current, motion, False
            k, state, sp = current
            if self.session is not None:
                if self.session.add(sp, label=k if sp is not None else None, motion=motion, micro=ML.is_micro(k, state, motion)):
                    self.draw_timeline()
                    self.draw_portrait()
            self.fps_label.config(text=info.split(" · ")[0])
            self.meta.config(text=info + f"\n标签切换 {flips} 次（迟滞 {self.make_stabilizer().hold} 帧）")
            self.redraw_stage()
            self.render_result()
        if self.running:
            left=max(0,int(self.deadline-time.monotonic()+1)) if self.deadline else None
            if left is not None:
                badge=f" · 剩余 {left}s"
            else:
                el=int(time.monotonic()-getattr(self,"session_started",time.monotonic()))
                badge=f" · {el//60}:{el%60:02d}"
            self.session_badge.config(text=self.session_title+badge)
            if self.deadline and left==0:self.stop_camera()
        self.animate_bars()
        self.root.after(30, self.ui_tick)

    # ------------------------------------------------------------------ rendering
    def redraw_stage(self):
        cv = self.stage
        W, H = max(cv.winfo_width(), 2), max(cv.winfo_height(), 2)
        cv.delete("all")
        c = self.c
        if self.frame is None:
            cx, cy = W / 2, H / 2 - 30
            cv.create_oval(cx - 38, cy - 38, cx + 38, cy + 38, fill=c["soft"], outline="")
            cv.create_polygon(rounded_points(cx - 18, cy - 10, cx + 18, cy + 15, 5), smooth=True, fill="", outline=c["accent"], width=2)
            cv.create_rectangle(cx - 7, cy - 15, cx + 7, cy - 10, fill=c["accent"], outline="")
            cv.create_oval(cx - 7, cy - 4, cx + 7, cy + 10, outline=c["accent"], width=2)
            cv.create_text(W / 2, H / 2 + 30, text="开启摄像头，记录此刻", font=(FONT, 14, "bold"), fill=c["ink"])
            cv.create_text(W / 2, H / 2 + 56, text="也可以选择一张照片识别 · 画面只在本机处理，不会上传", font=(FONT, 9), fill=c["muted"])
            self.round_corners(cv, W, H)
            return
        h0, w0 = self.frame.shape[:2]
        scale = min(W / w0, H / h0)
        w, h = max(1, int(w0 * scale)), max(1, int(h0 * scale))
        ox, oy = (W - w) // 2, (H - h) // 2
        img = cv2.resize(self.frame, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(img))
        cv.create_image(ox, oy, image=self.photo, anchor="nw")
        for box, k, state, sp in self.faces_view:
            x, y, bw, bh = box[:4]
            x0, y0, x1, y1 = ox + x * scale, oy + y * scale, ox + (x + bw) * scale, oy + (y + bh) * scale
            color = COLORS[k] if k >= 0 and state != "uncertain" else "#ffffff"
            self.round_rect(cv, x0, y0, x1, y1, max(6, (x1 - x0) * 0.12), color)
            tag = "识别中…" if state == "uncertain" else f"{ZH[k]} {sp[k]:.0%}" if k >= 0 else ""
            if tag:
                tx, ty = x0, max(oy + 2, y0 - 22)
                tid = cv.create_text(tx + 8, ty + 10, text=tag, anchor="w", font=(FONT, 9, "bold"), fill="#ffffff")
                bx = cv.bbox(tid)
                rid = cv.create_polygon(rounded_points(bx[0] - 7, bx[1] - 3, bx[2] + 7, bx[3] + 3, 8), smooth=True, fill=color if color != "#ffffff" else "#6b6f86", outline="")
                cv.tag_raise(tid, rid)
        self.round_corners(cv, W, H)

    def round_corners(self, cv, W, H, r=22):
        """Mask the stage corners with the window colour so the camera view reads as a rounded card."""
        bg = self.c["bg"]
        for x, y, sx, sy in ((0, 0, 1, 1), (W, 0, -1, 1), (0, H, 1, -1), (W, H, -1, -1)):
            pts = [x, y, x + sx * r, y]
            for k in range(1, 9):
                a = math.pi / 2 * k / 8
                pts += [x + sx * (r - r * math.sin(a)), y + sy * (r - r * math.cos(a))]
            cv.create_polygon(pts, fill=bg, outline=bg)

    @staticmethod
    def round_rect(cv, x0, y0, x1, y1, r, color):
        pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
        cv.create_polygon(pts, smooth=True, outline=color, fill="", width=2)

    def render_result(self):
        k, state, sp = self.current
        c = self.c
        self.dot.delete("all")
        if sp is None or k < 0:
            self.dot.create_oval(2, 2, 50, 50, fill=c["card2"], outline="")
            self.dot.create_text(26, 27, text="🙂", font=("Segoe UI Emoji", 16), fill=c["muted"])
            self.conf.config(text="")
            self.draw_conf(0.0, c["line"])
            if self.running:
                self.head.config(text="未检测到人脸", fg=c["ink"])
                self.sub.config(text="")
            self.chip.config(text="")
            for r in self.rows:
                r["target"] = 0.0
            self.render_motion()
            return
        color = COLORS[k] if state != "uncertain" else c["muted"]
        self.dot.create_oval(2, 2, 50, 50, fill=color, outline="")
        self.dot.create_text(26, 27, text=EMOJI[k] if state != "uncertain" else "…", font=("Segoe UI Emoji", 16))
        self.conf.config(text=f"{sp[k]:.0%}", fg=color)
        self.draw_conf(float(sp[k]) if state != "uncertain" else 0.0, color)
        self.head.config(text=headline(k, state, sp), fg=c["ink"])
        top = max(range(N), key=sp.__getitem__)
        detail = f"{ZH[k]} {sp[k]:.0%} · {CLASSES[k]}"
        if top != k:
            detail += f"  ｜ 最高 {ZH[top]} {sp[top]:.0%}"
        micro = self.settings.get("motion", True) and ML.is_micro(k, state, self.motion)
        self.sub.config(text=detail + ("  ｜ 微动" if micro else ""))
        self.chip.config(text="微动" if micro else "")
        for i, r in enumerate(self.rows):
            r["target"] = float(sp[i])
            r["label"].config(fg=c["ink"] if i == k else c["muted"], font=(FONT, 10, "bold" if i == k else "normal"))
            r["pct"].config(fg=COLORS[i] if i == k else c["muted"], text=f"{sp[i]:.0%}")
        self.render_motion()

    def motion_text(self):
        k, state, sp = self.current
        if self.photo_mode:
            return "运动解释（实验）：照片只有一帧，没有运动信息"
        if sp is None or k < 0:
            return "运动解释（实验）：未检测到人脸" if self.running else "运动解释（实验）：开始识别后显示眉、眼、鼻颊、嘴的局部运动"
        return ML.explain(k, state, self.motion)

    def render_motion(self):
        if not self.settings.get("motion", True) or not hasattr(self, "motion_basis"):
            return
        self.motion_basis.config(text=self.motion_text())
        self.draw_motion()
        self.draw_motion_map()

    def draw_motion(self):
        cv = getattr(self, "motion_bars", None)
        if cv is None:
            return
        c = self.c
        cv.delete("all")
        W = max(cv.winfo_width(), 240)
        m = self.motion if self.motion and self.motion.get("ready") else None
        cell = W / 4
        for g, name in enumerate(ML.GROUP_ZH):
            x = g * cell
            tid = cv.create_text(x, 8, text=name, anchor="w", font=(FONT, 9), fill=c["muted"])
            x0 = cv.bbox(tid)[2] + 6
            x1 = x + cell - 12
            cv.create_polygon(rounded_points(x0, 5, x1, 11, 3), smooth=True, fill=c["line"], outline="")
            v = m["groups"][g] if m else 0.0
            if v > 0.01:
                cv.create_polygon(rounded_points(x0, 5, max(x0 + 6, x0 + (x1 - x0) * v), 11, 3), smooth=True, fill=c["accent"], outline="")

    def draw_motion_map(self):
        cv = getattr(self, "motion_map", None)
        if cv is None:
            return
        c = self.c
        cv.delete("all")
        W, H = max(cv.winfo_width(), 200), int(cv.cget("height"))
        side = min(W, H - 22) - 6
        s = side / ML.P
        ox, oy = (W - side) / 2, (H - 22 - side) / 2
        cv.create_oval(ox + 5 * s, oy + 2 * s, ox + 59 * s, oy + 64 * s, outline=c["line"], width=2)
        m = self.motion if self.motion and self.motion.get("ready") else None
        acc = hex_rgb(c["accent"]); base = hex_rgb(c["card"])
        for i, (key, zh, x0, y0, x1, y1) in enumerate(ML.REGIONS):   # one dot per region: size and colour follow its score
            v = m["regions"][i] if m else 0.0
            a = 0.18 + 0.82 * v
            col = "#%02x%02x%02x" % tuple(int(base[j] + (acc[j] - base[j]) * a) for j in range(3))
            cx, cy, r = ox + (x0 + x1) / 2 * s, oy + (y0 + y1) / 2 * s, s * (2.2 + 2.6 * v)
            cv.create_oval(cx - r, cy - r, cx + r, cy + r, fill=col, outline="")
        if m is None:
            label = "等待连续画面…"
        else:
            top = [i for i in sorted(range(12), key=lambda i: -m["regions"][i]) if m["regions"][i] >= 0.05][:3]
            label = ("运动最多：" + " · ".join(f"{ML.REGION_ZH[i]} {m['regions'][i]:.0%}" for i in top)) if top else "各区域无明显运动"
        cv.create_text(W / 2, H - 9, text=label, font=(FONT, 9, "bold"), fill=c["ink"])

    def draw_conf(self, value, color):
        cv = getattr(self, "conf_bar", None)
        if cv is None:
            return
        self.conf_state = (value, color)
        cv.delete("all")
        w = max(cv.winfo_width(), 60)
        cv.create_polygon(rounded_points(0, 0, w, 6, 3), smooth=True, fill=self.c["line"], outline="")
        if value > 0.01:
            cv.create_polygon(rounded_points(0, 0, max(8, w * value), 6, 3), smooth=True, fill=color, outline="")

    def animate_bars(self):
        c = self.c
        for i, r in enumerate(self.rows):
            if abs(r["value"] - r["target"]) < 0.002 and r.get("drawn") == r["value"]:
                continue
            r["value"] += (r["target"] - r["value"]) * 0.35
            cv = r["bar"]
            w = max(cv.winfo_width(), 40)
            cv.delete("all")
            cv.create_oval(0, 0, 8, 8, fill=c["line"], outline="")
            cv.create_rectangle(4, 0, w - 4, 8, fill=c["line"], outline="")
            cv.create_oval(w - 8, 0, w, 8, fill=c["line"], outline="")
            if r["value"] > 0.004:
                ww = max(8, w * r["value"])
                cv.create_oval(0, 0, 8, 8, fill=COLORS[i], outline="")
                cv.create_rectangle(4, 0, max(4, ww - 4), 8, fill=COLORS[i], outline="")
                cv.create_oval(ww - 8, 0, ww, 8, fill=COLORS[i], outline="")
            r["drawn"] = r["value"]

    def draw_timeline(self):
        cv = getattr(self, "timeline", None)
        if cv is None:
            return
        c = self.c
        cv.delete("all")
        W, H = max(cv.winfo_width(), 200), max(cv.winfo_height(), 160)
        samples = self.session.samples if self.session else []
        end = samples[-1]["t"] if samples else 0
        start = max(0, end - 90)
        span = max(10, end - start)
        top, bottom = 10, H - 70
        for lv in (0, .5, 1):
            y = bottom - lv * (bottom - top)
            cv.create_line(30, y, W - 6, y, fill=c["line"])
            cv.create_text(26, y, text=f"{int(lv*100)}", anchor="e", fill=c["muted"], font=(FONT, 8))
        pts_by = {}
        for s in samples:
            if s["t"] < start:
                continue
            x = 30 + (s["t"] - start) / span * (W - 36)
            if s["p"] is None:
                cv.create_rectangle(x, bottom + 8, x + 3, bottom + 22, fill=c["line"], outline="")
                pts_by.setdefault("gap", []).append(x)
                continue
            k = s["k"]
            cv.create_rectangle(x, bottom + 8, x + max(2, .5 / span * (W - 36)), bottom + 22, fill=COLORS[k], outline="")
            if s.get("mi"):
                cv.create_oval(x - 2, bottom + 1, x + 3, bottom + 6, fill=c["accent"], outline="")
            for i in range(N):
                pts_by.setdefault(i, []).append((x, bottom - s["p"][i] * (bottom - top)))
        for i in range(N):
            pts = pts_by.get(i, [])
            if len(pts) >= 2 and max(bottom - p[1] for p in pts) > 0.15 * (bottom - top):
                cv.create_line(*[v for p in pts for v in p], fill=COLORS[i], width=2, smooth=True)
        if not samples:
            cv.create_text(W / 2, (top + bottom) / 2, text="开始识别后，这里会显示最近 90 秒的变化", fill=c["muted"], font=(FONT, 9))
        cv.create_text(30, bottom + 34, text=f"{start:.0f}s", anchor="w", fill=c["muted"], font=(FONT, 8))
        cv.create_text(W - 6, bottom + 34, text=f"{end:.0f}s", anchor="e", fill=c["muted"], font=(FONT, 8))
        x = 30
        for i in range(N):
            cv.create_oval(x, H - 18, x + 8, H - 10, fill=COLORS[i], outline="")
            cv.create_text(x + 11, H - 14, text=ZH[i], anchor="w", fill=c["muted"], font=(FONT, 8))
            x += (W - 36) / N

    def draw_portrait(self):
        cv = getattr(self, "portrait", None)
        if cv is None:
            return
        c = self.c
        cv.delete("all")
        W, H = max(cv.winfo_width(), 200), int(cv.cget("height"))
        s = self.session.summary() if self.session else None
        means = s["means"] if s else [0] * N
        cx, cy, R = W / 2, H / 2, min(W, H) / 2 - 28
        def pt(i, r):
            a = i * 2 * math.pi / N - math.pi / 2
            return cx + r * math.cos(a), cy + r * math.sin(a)
        for lv in (.25, .5, .75, 1):
            cv.create_polygon([v for i in range(N) for v in pt(i, R * lv)], fill="", outline=c["line"])
        for i in range(N):
            cv.create_line(cx, cy, *pt(i, R), fill=c["line"])
            cv.create_text(*pt(i, R + 15), text=ZH[i], fill=c["muted"], font=(FONT, 9))
        cv.create_polygon([v for i in range(N) for v in pt(i, R * max(means[i], .015))], fill="#9c9ff0" if not self.dark else "#4a4d8a",
                          outline=c["accent"], width=2, stipple="gray50" if not self.dark else "")
        if s and s["samples"]:
            stab = f'{s["stability"]:.0%}' if s["stability"] is not None else "样本不足"
            flips = f'{s["flips_per_min"]:.1f} 次/分' if s["flips_per_min"] is not None else "样本不足"
            self.metrics.config(fg=self.c["ink"], text=f'有效采样 {s["samples"]} · 时长 {s["duration"]:.0f} 秒 · 平均得分 {s["confidence"]:.0%}\n'
                                     f'预测稳定度 {stab} · 标签切换 {flips}\n'
                                     f'表情占比 ' + "  ·  ".join(f"{z} {v:.0%}" for z, v in self.session.top_shares()) +
                                     f'\n\n{self.session.narrative()}')
        else:
            self.metrics.config(text="暂无记录 · 开始识别或选择一张照片后，这里会实时生成七维情绪画像与中文小结。", fg=self.c["muted"])

    # ------------------------------------------------------------------ photo
    def open_image(self):
        path = filedialog.askopenfilename(title="选择照片", filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp"), ("全部", "*.*")])
        if not path:
            return
        self.stop_camera()
        try:
            self.ensure_model()
            bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("无法读取这张图片")
            faces = self.detector.detect(bgr, max_side=1280)[: (3 if self.settings.get("multi") else 1)]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self.session = EmotionSession("photo", self.model_name())
            self.saved_report = None
            view = []
            for f in faces:
                k, state, sp = self.make_stabilizer().single(self.model.predict(rgb, f))
                view.append((f, k, state, sp))
            self.frame, self.faces_view, self.motion, self.photo_mode = rgb, view, None, True
            self.current = (view[0][1], view[0][2], view[0][3]) if view else (-1, "none", None)
            if view:
                self.session.add(view[0][3], 0, True, label=view[0][1])
            self.redraw_stage()
            self.render_result()
            if not view:
                self.head.config(text="未检测到人脸")
                self.sub.config(text="换一张正脸、光线充足的照片试试")
            self.draw_timeline()
            self.draw_portrait()
            self.finish_session()
            self.set_status(f"识别完成 · 检测到 {len(faces)} 张人脸" if faces else "这张图片里没有检测到人脸")
        except Exception as e:
            messagebox.showerror("识别失败", str(e))
        finally:
            self.release_model()

    # ------------------------------------------------------------------ exports
    def composed_image(self, watermark=True):
        c = THEMES["light"]
        frame = Image.fromarray(self.frame) if self.frame is not None else Image.new("RGB", (960, 540), c["stage"])
        frame.thumbnail((1280, 960))
        W = max(960, frame.width)
        img = Image.new("RGB", (W, frame.height + 150), c["bg"])
        img.paste(frame, ((W - frame.width) // 2, 0))
        d = ImageDraw.Draw(img)
        sx = frame.width / (self.frame.shape[1] if self.frame is not None else frame.width)
        off = (W - frame.width) // 2
        small = load_font(18, True)
        for box, k, state, sp in self.faces_view:
            x, y, bw, bh = [v * sx for v in box[:4]]
            col = hex_rgb(COLORS[k]) if k >= 0 and state != "uncertain" else (255, 255, 255)
            d.rounded_rectangle((off + x, y, off + x + bw, y + bh), radius=int(bw * .12), outline=col, width=3)
            tag = "识别中…" if state == "uncertain" else f"{ZH[k]} {sp[k]:.0%}"
            tw = d.textlength(tag, font=small)
            d.rounded_rectangle((off + x, max(0, y - 30), off + x + tw + 16, max(26, y - 4)), radius=8, fill=col if col != (255, 255, 255) else (107, 111, 134))
            d.text((off + x + 8, max(2, y - 28)), tag, font=small, fill=(255, 255, 255))
        k, state, sp = self.current
        big, mid = load_font(34, True), load_font(18)
        y0 = frame.height + 22
        if sp is not None and k >= 0:
            d.ellipse((30, y0 + 6, 86, y0 + 62), fill=hex_rgb(COLORS[k]))
            d.text((106, y0), headline(k, state, sp), font=big, fill=hex_rgb(c["ink"]))
            d.text((106, y0 + 50), f"{ZH[k]} {sp[k]:.0%} · {CLASSES[k]}", font=mid, fill=hex_rgb(c["muted"]))
            if self.settings.get("motion", True) and not self.photo_mode:
                d.text((106, y0 + 80), self.motion_text()[:44], font=load_font(14), fill=hex_rgb(c["muted"]))
            bx = W - 420
            for i in range(N):
                yy = y0 + 4 + (i % 4) * 26
                xx = bx + (i // 4) * 200
                d.text((xx, yy), ZH[i], font=load_font(15), fill=hex_rgb(c["muted"]))
                d.rounded_rectangle((xx + 40, yy + 6, xx + 170, yy + 14), radius=4, fill=hex_rgb(c["line"]))
                d.rounded_rectangle((xx + 40, yy + 6, xx + 40 + max(8, 130 * sp[i]), yy + 14), radius=4, fill=hex_rgb(COLORS[i]))
        else:
            d.text((30, y0 + 10), "未检测到人脸", font=big, fill=hex_rgb(c["ink"]))
        if watermark:
            mark = "灵犀 EmoNexus · " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " · 本机识别"
            f = load_font(16)
            tw = d.textlength(mark, font=f)
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)
            od.rounded_rectangle((W - tw - 40, frame.height - 44, W - 12, frame.height - 12), radius=12, fill=(20, 22, 40, 120))
            od.text((W - tw - 26, frame.height - 40), mark, font=f, fill=(255, 255, 255, 235))
            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
        return img

    def save_snapshot(self):
        if self.frame is None:
            self.set_status("暂无画面")
            return
        try:
            path = pictures_root() / (datetime.now().strftime("EmoNexus-%Y%m%d-%H%M%S-%f") + ".png")
            self.composed_image().save(path)
            self.set_status(f"截图已保存：{path}")
        except Exception as e:
            self.set_status(f"截图保存失败：{e}")

    def portrait_image(self):
        c = THEMES["light"]
        s = self.session.summary()
        img = Image.new("RGB", (1080, 1300), c["bg"])
        d = ImageDraw.Draw(img)
        d.text((48, 36), "灵犀 EmoNexus · 情绪画像", font=load_font(38, True), fill=hex_rgb(c["ink"]))
        d.text((48, 92), self.session.started.replace("T", " ") + " · " + self.session.model, font=load_font(20), fill=hex_rgb(c["muted"]))
        if self.frame is not None:
            fr = self.composed_image(False)
            fr.thumbnail((984, 430))
            img.paste(fr, ((1080 - fr.width) // 2, 140))
        cx, cy, R = 280, 820, 190
        def pt(i, r):
            a = i * 2 * math.pi / N - math.pi / 2
            return cx + r * math.cos(a), cy + r * math.sin(a)
        for lv in (.25, .5, .75, 1):
            d.polygon([pt(i, R * lv) for i in range(N)], outline=hex_rgb(c["line"]))
        f = load_font(20)
        for i in range(N):
            d.line([(cx, cy), pt(i, R)], fill=hex_rgb(c["line"]))
            x, y = pt(i, R + 30)
            d.text((x - 20, y - 12), ZH[i], font=f, fill=hex_rgb(c["muted"]))
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(ov).polygon([pt(i, R * max(v, .015)) for i, v in enumerate(s["means"])], fill=(99, 102, 217, 90), outline=(99, 102, 217, 255))
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
        d = ImageDraw.Draw(img)
        for i, v in enumerate(s["means"]):
            y = 640 + i * 46
            d.text((560, y), f"{ZH[i]}  {v:.1%}", font=f, fill=hex_rgb(c["ink"]))
            d.rounded_rectangle((700, y + 9, 1030, y + 19), radius=5, fill=hex_rgb(c["line"]))
            d.rounded_rectangle((700, y + 9, 700 + max(10, 330 * v), y + 19), radius=5, fill=hex_rgb(COLORS[i]))
        text = self.session.narrative()
        lines, cur = [], ""
        for ch in text:
            cur += ch
            if d.textlength(cur, font=f) > 980 or ch == "。":
                lines.append(cur)
                cur = ""
        if cur:
            lines.append(cur)
        for j, line in enumerate(lines[:6]):
            d.text((48, 1092 + j * 32), line, font=f, fill=hex_rgb(c["ink"]))
        return img

    def finish_session(self):
        if self.session is None or not self.session.summary()["samples"] or self.saved_report:
            return
        try:
            folder = documents_root() / "reports" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            folder.mkdir(parents=True)
            (folder / "report.html").write_text(self.session.html_report(), encoding="utf-8")
            (folder / "data.json").write_text(json.dumps(self.session.payload(), ensure_ascii=False, indent=1), encoding="utf-8")
            (folder / "timeline.csv").write_text(self.session.csv(),encoding="utf-8")
            self.portrait_image().save(folder / "portrait.png")
            self.saved_report = folder / "report.html"
            self.tabs.select(2)
            self.set_status("观察手记已保存")
            self.refresh_archive()
        except Exception as e:
            self.set_status(f"报告保存失败：{e}")

    def open_report(self):
        if self.running:
            self.stop_camera()
        self.finish_session()
        if self.saved_report:
            webbrowser.open(self.saved_report.as_uri())
        else:
            self.set_status("暂无记录，先开启摄像头或选择照片")

    # ------------------------------------------------------------------ dialogs
    def dialog(self, title, w, h):
        c = self.c
        top = tk.Toplevel(self.root)
        top.title(title)
        top.configure(bg=c["bg"])
        top.geometry(f"{w}x{h}+{self.root.winfo_rootx() + 80}+{self.root.winfo_rooty() + 60}")
        top.transient(self.root)
        try:
            top.iconbitmap(res_path("assets", "icon.ico"))
        except Exception:
            pass
        return top

    def open_settings(self):
        c = self.c
        top = self.dialog("设置", 480, 680)
        tk.Label(top, text="设置", font=(FONT, 16, "bold"), fg=c["ink"], bg=c["bg"]).pack(anchor="w", padx=22, pady=(16, 0))
        tk.Label(top, text="识别、外观与耗电", font=(FONT, 9), fg=c["muted"], bg=c["bg"]).pack(anchor="w", padx=22)
        body = tk.Frame(top, bg=c["card"], padx=20, pady=12)
        body.pack(fill="both", expand=True, padx=16, pady=12)
        vars_ = {}
        def row(label, widget_fn):
            f = tk.Frame(body, bg=c["card"])
            f.pack(fill="x", pady=7)
            tk.Frame(body, bg=c["line"], height=1).pack(fill="x")
            tk.Label(f, text=label, font=(FONT, 10), fg=c["ink"], bg=c["card"], width=12, anchor="w").pack(side="left")
            widget_fn(f).pack(side="right")
        vars_["camera"] = tk.StringVar(value=str(self.settings.get("camera", 0)))
        row("摄像头编号", lambda f: ttk.Combobox(f, textvariable=vars_["camera"], values=["0", "1", "2", "3"], width=12, state="readonly"))
        vars_["fps"] = tk.StringVar(value=str(self.settings.get("fps", 15)))
        row("最高帧率", lambda f: ttk.Combobox(f, textvariable=vars_["fps"], values=[str(v) for v in FPS_CHOICES], width=12, state="readonly"))
        vars_["smooth"] = tk.StringVar(value=self.settings.get("smooth", "标准"))
        row("平滑程度", lambda f: ttk.Combobox(f, textvariable=vars_["smooth"], values=list(SMOOTH_CHOICES), width=12, state="readonly"))
        vars_["theme"] = tk.StringVar(value={"system": "跟随系统", "light": "浅色", "dark": "深色"}[self.settings.get("theme", "system")])
        row("外观", lambda f: ttk.Combobox(f, textvariable=vars_["theme"], values=["跟随系统", "浅色", "深色"], width=12, state="readonly"))
        vars_["multi"] = tk.BooleanVar(value=bool(self.settings.get("multi")))
        row("多人识别（最多 3 人）", lambda f: tk.Checkbutton(f, variable=vars_["multi"], bg=c["card"], activebackground=c["card"], selectcolor=c["card2"]))

        vars_["eco"] = tk.BooleanVar(value=bool(self.settings.get("eco")))
        row(f"省电（每秒最多 {ECO_FPS} 次）", lambda f: tk.Checkbutton(f, variable=vars_["eco"], bg=c["card"], activebackground=c["card"], selectcolor=c["card2"]))
        vars_["keep_awake"] = tk.BooleanVar(value=bool(self.settings.get("keep_awake", True)))
        row("识别时保持屏幕常亮", lambda f: tk.Checkbutton(f, variable=vars_["keep_awake"], bg=c["card"], activebackground=c["card"], selectcolor=c["card2"]))
        vars_["motion"] = tk.BooleanVar(value=bool(self.settings.get("motion", True)))
        row("运动解释层（实验）", lambda f: tk.Checkbutton(f, variable=vars_["motion"], bg=c["card"], activebackground=c["card"], selectcolor=c["card2"]))
        tk.Label(body, text=f"模型：{self.cfg.get('name', '')}（极速，唯一）· 仅在本机运行\n运动解释层：只在模型已处理的画面上计算光流，不增加模型；省电时随识别频率降低。不是微表情分类器，仅供参考。", font=(FONT, 9), fg=c["muted"], bg=c["card"],
                 anchor="w", wraplength=360, justify="left").pack(fill="x", pady=(10, 0))
        def save():
            old_theme, old_motion = self.settings.get("theme"), self.settings.get("motion", True)
            self.settings.update(camera=int(vars_["camera"].get()), fps=int(vars_["fps"].get()), smooth=vars_["smooth"].get(),
                                 multi=bool(vars_["multi"].get()), eco=bool(vars_["eco"].get()),
                                 keep_awake=bool(vars_["keep_awake"].get()), motion=bool(vars_["motion"].get()),
                                 theme={"跟随系统": "system", "浅色": "light", "深色": "dark"}[vars_["theme"].get()])
            self.save_settings()
            top.destroy()
            if self.settings["theme"] != old_theme or self.settings["motion"] != old_motion:
                running = self.running
                self.stop_camera()
                self.build_ui()
                if running:
                    self.start_camera()
            elif self.running:
                self.start_camera()
            self.paint_segments()
            self.set_status("设置已保存")
        self.button(body, "保存", save, "primary").pack(fill="x", pady=(10, 0))

    def open_history(self):
        c = self.c
        top = self.dialog("历史记录", 600, 500)
        tk.Label(top, text="历史记录", font=(FONT, 16, "bold"), fg=c["ink"], bg=c["bg"]).pack(anchor="w", padx=20, pady=(16, 0))
        tk.Label(top, text="双击打开报告 · 按住 Ctrl 选择两份记录进行对比", font=(FONT, 9), fg=c["muted"], bg=c["bg"]).pack(anchor="w", padx=20, pady=(0, 4))
        frame = tk.Frame(top, bg=c["card"])
        frame.pack(fill="both", expand=True, padx=16, pady=8)
        lb = tk.Listbox(frame, font=(FONT, 11), bg=c["card"], fg=c["ink"], selectbackground=c["accent"], selectforeground=c["accent_fg"],
                        relief="flat", highlightthickness=0, activestyle="none",selectmode="extended", bd=0)
        lb.pack(fill="both", expand=True, padx=12, pady=12)
        folders = sorted((documents_root() / "reports").glob("*"), reverse=True)[:200]
        items = []
        for f in folders:
            try:
                data = json.loads((f / "data.json").read_text(encoding="utf-8"))
                s = data["summary"]
                dom = s.get("dominant")
                zh = ZH[CLASSES.index(dom)] if dom in CLASSES else (dom or "—")
                emo = EMOJI[CLASSES.index(dom)] if dom in CLASSES else "·"
                lb.insert("end", f'  {emo}  {data.get("title") or "观察手记"} · 主要{zh}    {data["started"].replace("T", " ")[:16]} · {"摄像头" if data["mode"] == "camera" else "照片"} {s["duration"]:.0f} 秒')
                items.append(f)
            except Exception:
                continue
        if not items:
            lb.insert("end", "")
            lb.insert("end", "  还没有记录")
            lb.insert("end", "  停止识别或识别一张照片后，会自动保存观察手记")
            lb.config(fg=c["muted"])
        def open_sel(event=None):
            sel = lb.curselection()
            if sel and sel[0] < len(items):
                webbrowser.open((items[sel[0]] / "report.html").as_uri())
        lb.bind("<Double-Button-1>", open_sel)
        bar = tk.Frame(top, bg=c["bg"])
        bar.pack(fill="x", padx=16, pady=(0, 14))
        self.button(bar, "打开报告", open_sel, "primary").pack(side="left")
        def compare():
            chosen=[items[i] for i in lb.curselection() if i<len(items)]
            if len(chosen)!=2:
                messagebox.showinfo("两次观察对比","按住 Ctrl 选择两份记录",parent=top);return
            self.compare_sessions(chosen)
        self.button(bar,"对比两次",compare).pack(side="left",padx=8)
        self.button(bar, "打开文件夹", lambda: os.startfile(str(documents_root() / "reports")) if os.name == "nt" else None).pack(side="left", padx=8)
        self.button(bar, "截图文件夹", lambda: os.startfile(str(pictures_root())) if os.name == "nt" else None).pack(side="left")

    def choose_session(self):
        top=self.dialog("观察方式",360,320)
        for title,seconds in [("日常观察",0),("专注片刻",30),("演讲练习",60),("深度观察",180)]:
            def choose(t=title,n=seconds):
                if self.running:self.stop_camera()
                self.session_title,self.session_limit=t,n
                self.session_badge.config(text=t);top.destroy()
            self.button(top,title+(f" · {seconds} 秒" if seconds else " · 自由时长"),choose).pack(fill="x",padx=22,pady=10)

    def mark_moment(self):
        if self.session and self.session.mark():
            self.set_status(f"已标记 · {len(self.session.markers)} 个关键时刻")

    def export_csv(self):
        if not self.session or not self.session.samples:return
        path=filedialog.asksaveasfilename(title="导出时间轴",defaultextension=".csv",initialfile="EmoNexus-timeline.csv",filetypes=[("CSV","*.csv")])
        if path:Path(path).write_text(self.session.csv(),encoding="utf-8");self.set_status("时间轴已导出")

    @staticmethod
    def aligned_means(data):
        classes=data.get("classes",CLASSES);means=data.get("summary",{}).get("means",data.get("mean_probabilities",[]))
        q=[means[classes.index(c)] if c in classes and classes.index(c)<len(means) else 0 for c in CLASSES]
        return [v/(sum(q) or 1) for v in q]

    def refresh_archive(self):
        records=[]
        for p in sorted((documents_root()/"reports").glob("*/data.json"),reverse=True)[:200]:
            try:records.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:pass
        recent=[]
        for o in records:
            try:
                if (datetime.now()-datetime.fromisoformat(o["started"])).days<7:recent.append(o)
            except Exception:pass
        means=[sum(self.aligned_means(o)[i] for o in recent)/max(1,len(recent)) for i in range(N)]
        dominant=ZH[max(range(N),key=means.__getitem__)] if recent else "—"
        self.archive_summary.config(text=f"近七天 · {len(recent)} 次观察\n主要表情 · {dominant}\n\n已保存 {len(records)} 份观察手记")

    def compare_sessions(self,folders):
        import html
        data=[json.loads((p/"data.json").read_text(encoding="utf-8")) for p in folders]
        a,b=[self.aligned_means(d) for d in data]
        rows="".join(f"<tr><td>{ZH[i]}</td><td>{a[i]:.1%}</td><td>{b[i]:.1%}</td><td>{(b[i]-a[i])*100:+.1f}</td></tr>" for i in range(N))
        page=f"<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>灵犀 · 两次观察</title><style>body{{background:#f5f5f7;color:#1d1d1f;font:16px -apple-system,system-ui,sans-serif;margin:0}}main{{max-width:780px;margin:40px auto;padding:28px}}section{{background:white;border-radius:26px;padding:28px}}h1{{font-size:36px}}p{{color:#86868b}}table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;padding:16px 4px;border-bottom:1px solid #eee}}</style><main><p>灵犀 EmoNexus · REVIEW STUDIO</p><h1>两次观察，一起看</h1><p>A · {html.escape(data[0]['started'])}<br>B · {html.escape(data[1]['started'])}</p><section><table><tr><th>表情</th><th>A</th><th>B</th><th>得分差值</th></tr>{rows}</table></section></main>"
        path=documents_root()/"comparison.html";path.write_text(page,encoding="utf-8");webbrowser.open(path.as_uri())

    def on_close(self):
        self.stop_camera(release=True)
        self.root.destroy()


# ---------------------------------------------------------------------- self tests
def selftest(out):
    lines = []
    try:
        import hashlib
        onnx_files = sorted(p.relative_to(model_root()).as_posix() for p in model_root().rglob("*.onnx"))
        assert onnx_files == ["models/mbf/emotion.onnx"], onnx_files
        cfg = json.loads((model_root() / MODEL_PRESET / "config.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256((model_root() / "models/mbf/emotion.onnx").read_bytes()).hexdigest()
        assert digest == cfg["sha256"] == "32bb1c7293e407c8814adbdf3557eb88587afefd2f5128f0c433405fa8a3f07c", digest
        lines.append(f"SINGLE MODEL: {onnx_files[0]} sha256 {digest}")
        for key in [MODEL_PRESET]:
            m = fer_core.EmotionModel(str(model_root() / key), prefer_gpu=False)
            img = np.empty((480,640,3),np.uint8);img[:]=(185,115,65)
            lm = [[280, 200], [360, 205], [320, 250], [290, 300], [350, 302]]
            p = m.predict(img, (230, 130, 180, 220, 0.9, lm))
            assert m.classes == CLASSES and len(p) == N and np.isfinite(p).all() and abs(p.sum() - 1) < 1e-4
            t = time.perf_counter()
            for _ in range(5):
                m.predict(img, (230, 130, 180, 220, 0.9, lm))
            lines.append(f"{key}: PASS {m.inputs} {m.provider} {(time.perf_counter()-t)/5*1000:.1f} ms {np.round(p, 3).tolist()}")
            m.close()
        fer_core.FaceDetector(res_path("assets", "face_detection_yunet_2023mar.onnx")).detect(np.zeros((480, 640, 3), np.uint8))
        st = Stabilizer()
        happy = [0.02] * N
        happy[CLASSES.index("happiness")] = 1 - 0.02 * (N - 1)
        sad = [0.02] * N
        sad[CLASSES.index("sadness")] = 1 - 0.02 * (N - 1)
        for _ in range(4):
            st.update(happy)
        k, state, _ = st.update(sad)
        assert k == CLASSES.index("happiness"), "hysteresis must hold the previous label"
        for _ in range(8):
            k, state, _ = st.update(sad)
        assert k == CLASSES.index("sadness") and st.switches == 1
        k, state, _ = Stabilizer().single([1 / N] * N)
        assert state == "stable" and 0 <= k < 7
        session = EmotionSession("test", "极速模型")
        session.add(happy, 0, True, label=CLASSES.index("happiness"))
        session.add(sad, .5, True, label=CLASSES.index("sadness"))
        assert [z for z, _ in session.top_shares()] == ["开心", "悲伤"]
        assert session.summary()["label_switches"] == 1 and "<html" in session.html_report() and len(session.payload()["classes"])==7
        # 4.0 运动解释层: head motion compensated, local motion found, finite, cheap
        res = {}
        for kind in ["still", "head", "mouth", "brow"]:
            mx = ML.MotionExplainer()
            for f in range(8):
                r = mx.update(ML.synthetic_patch(kind, f), f / 15.0)
            assert r["ready"] and all(math.isfinite(v) and 0 <= v <= 1 for v in r["regions"]), kind
            res[kind] = r
        assert max(res["still"]["regions"]) < ML.MOVE and res["head"]["head_large"] and max(res["head"]["regions"]) < ML.MOVE
        assert res["mouth"]["groups"][3] >= ML.MOVE > res["mouth"]["groups"][0] and res["brow"]["groups"][0] >= ML.MOVE > res["brow"]["groups"][3]
        assert ML.is_micro(6, "stable", res["mouth"]) and ML.explain(6, "stable", res["mouth"]).startswith("微动")
        img = np.zeros((480, 640, 3), np.uint8)
        img[:] = (120, 130, 140)
        patch = ML.sample_patch(img, (280, 200), (360, 205))
        assert patch.shape == (64, 64) and np.isfinite(patch).all()
        seq = [ML.synthetic_patch("mouth", f) for f in range(8)]
        mx = ML.MotionExplainer(); t = time.perf_counter()
        for f in range(60):
            mx.update(seq[f % 8], f / 15.0)
        lines.append(f"MOTION LAYER: PASS {(time.perf_counter()-t)/60*1000:.2f} ms/frame (synthetic patches) mouth={np.round(res['mouth']['groups'],2).tolist()} head={res['head']['head']:.1f}")
        lines.append("SELFTEST OK")
    except Exception:
        import traceback
        lines.append(traceback.format_exc())
        lines.append("SELFTEST FAILED")
    Path(out).write_text("\n".join(lines), encoding="utf-8")
    return 0 if lines[-1] == "SELFTEST OK" else 1


def ui_smoke(folder):
    """Exercise the real Tk widgets and exports with clearly marked synthetic data."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    app = App(root)
    root.update()
    frame = np.full((720, 1280, 3), (200, 204, 222), np.uint8)
    cv2.putText(frame, "UI TEST / SYNTHETIC DATA", (380, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 60, 90), 3)
    probs = [0.03, 0.02, 0.03, 0.72, 0.04, 0.06, 0.10]
    app.session = EmotionSession("test", "界面自检 · 合成数据")
    st = Stabilizer()
    for i in range(30):
        p = probs if i < 18 else [0.03, 0.02, 0.03, 0.10, 0.04, 0.06, 0.72]
        k, state, sp = st.update(p)
        app.session.add(sp, i * .5, True, label=k)
    app.frame = frame
    app.faces_view = [((520, 200, 240, 300), k, state, sp)]
    app.current = (k, state, sp)
    mx = ML.MotionExplainer()
    for f in range(8):   # synthetic local mouth motion on a 平静 face -> 微动
        app.motion = mx.update(ML.synthetic_patch("mouth", f), f / 15.0)
    assert app.motion["ready"] and ML.is_micro(k, state, app.motion)
    app.session.add(sp, 15.5, True, label=k, motion=app.motion, micro=True)
    app.render_result()
    for _ in range(20):
        app.animate_bars()
    app.redraw_stage()
    app.draw_timeline()
    app.draw_portrait()
    root.update()
    assert app.head.cget("text") == "平静", app.head.cget("text")
    assert app.motion_basis.cget("text").startswith("微动"), app.motion_basis.cget("text")
    assert app.chip.cget("text") == "微动"
    assert app.motion_basis.winfo_rooty() >= app.stage.winfo_rooty() + app.stage.winfo_height(), "motion row must not cover the camera"
    assert "motion_brow_l" in app.session.csv() and app.session.motion_summary()["micro"] == 1
    for width, height in [(900, 600), (1000, 700)]:
        root.geometry(f"{width}x{height}+20+20")
        root.update()
        app.fit_layout()
        root.update()
        for b in app.tool_buttons:
            assert b.winfo_x() + b.winfo_width() <= app.toolbar.winfo_width() + 1
        print(f"UI {width}x{height}: stage {app.stage.winfo_height()} px, result card bottom {app.motion_basis.winfo_rooty()+app.motion_basis.winfo_height()-app.root.winfo_rooty()}", flush=True)
        assert app.stage.winfo_height() > height * 0.45, "camera view must stay large"
    app.composed_image().save(folder / "synthetic-snapshot.png")
    app.portrait_image().save(folder / "synthetic-portrait.png")
    (folder / "synthetic-report.html").write_text(app.session.html_report(), encoding="utf-8")
    try:
        from PIL import ImageGrab
        root.geometry("1000x700+0+0")
        root.update()
        time.sleep(0.3)
        root.update()
        ImageGrab.grab(bbox=(root.winfo_rootx(), root.winfo_rooty(), root.winfo_rootx() + root.winfo_width(),
                             root.winfo_rooty() + root.winfo_height())).save(folder / "windows-ui.png")
        app.settings["theme"] = "dark"
        app.build_ui()
        app.frame, app.faces_view, app.current = frame, [((520, 200, 240, 300), k, state, sp)], (k, state, sp)
        app.motion = mx.result()
        app.render_result()
        app.redraw_stage()
        root.update()
        time.sleep(0.3)
        root.update()
        ImageGrab.grab(bbox=(root.winfo_rootx(), root.winfo_rooty(), root.winfo_rootx() + root.winfo_width(),
                             root.winfo_rooty() + root.winfo_height())).save(folder / "windows-ui-dark.png")
    except Exception as e:
        print("screen grab skipped:", e)
    app.session = None
    root.destroy()
    print("UI SMOKE OK")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--selftest":
        sys.exit(selftest(sys.argv[2]))
    if len(sys.argv) >= 3 and sys.argv[1] == "--ui-smoke":
        ui_smoke(sys.argv[2])
        sys.exit(0)
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    try:
        root.iconbitmap(default=res_path("assets", "icon.ico"))
    except Exception:
        pass
    try:
        App(root)
        root.mainloop()
    except Exception as e:
        messagebox.showerror("EmoNexus 无法启动", str(e))
        sys.exit(1)
