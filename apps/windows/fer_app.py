"""实时面部表情识别 · Windows 桌面版（Tkinter + OpenCV + ONNX Runtime）

目录结构（打包后）：
  EmoNexus.exe
  model/emotion.onnx, model/config.json     ← 换模型只替换这两个文件
  _internal/...                             ← 运行库（含 YuNet 人脸检测模型）
"""
import gc
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

import fer_core

APP_TITLE = "EmoNexus（灵犀）—— 基于端侧人工智能的实时情感感知系统"
TARGET_FPS = 18          # 摄像头处理帧率上限
SMOOTH = 0.6             # 概率指数平滑，与网页版一致
VIEW_W, VIEW_H = 720, 540


def app_dir():
    return os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))


def res_path(*p):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, *p)


def find_model_dir():
    here = app_dir()
    for d in (os.path.join(here, "model"),
              os.path.join(here, "..", "model"),
              os.path.join(here, "..", "..", "docs", "model")):
        if os.path.isfile(os.path.join(d, "config.json")):
            return os.path.abspath(d)
    raise FileNotFoundError("找不到 model/config.json，请把 model 文件夹放在程序旁边")


def load_font(size):
    for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/simhei.ttf",
              "C:/Windows/Fonts/simsun.ttc", "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
              "/System/Library/Fonts/PingFang.ttc"):
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                pass
    return None


def annotate(rgb, box, label, font):
    """画人脸框和中文标签，返回 PIL Image。"""
    img = Image.fromarray(rgb)
    if box is None:
        return img
    d = ImageDraw.Draw(img)
    x, y, w, h = box[:4]
    lw = max(2, img.width // 200)
    d.rectangle([x, y, x + w, y + h], outline=(62, 207, 142), width=lw)
    if label:
        if font is None:
            font = ImageFont.load_default()
        tb = d.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y - th - 12)
        d.rectangle([x, ty, x + tw + 12, ty + th + 12], fill=(62, 207, 142))
        d.text((x + 6, ty + 6 - tb[1]), label, fill=(8, 19, 13), font=font)
    return img


class App:
    def __init__(self, root):
        self.root = root
        root.title(APP_TITLE)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.model = None
        self.detector = None
        self.model_dir = None
        self.cap = None
        self.thread = None
        self.running = False
        self.cam_index = 0
        self.lock = threading.Lock()
        self.latest = None          # 最新一帧：(PIL.Image, probs or None, info)
        self.msg = None             # 状态消息：(text, is_error)
        self.smoothed = None
        self.font = load_font(22)
        self.photo = None
        self._build_ui()
        self.root.after(30, self.ui_tick)
        try:
            self.model_dir = find_model_dir()
            self.set_status(f"模型目录：{self.model_dir}。点击“开启摄像头”或“上传图片”。")
        except Exception as e:
            self.set_status(str(e))

    # ---------- UI ----------
    def _build_ui(self):
        self.root.configure(bg="#0f1115")
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("G.Horizontal.TProgressbar", troughcolor="#252a33", background="#3ecf8e", thickness=14)
        f_cn = ("Microsoft YaHei UI", 11)

        left = tk.Frame(self.root, bg="#0f1115")
        left.grid(row=0, column=0, padx=10, pady=10, sticky="n")
        self.view = tk.Label(left, bg="#000", width=VIEW_W, height=VIEW_H, text="点击下方按钮开启摄像头",
                             fg="#aaa", font=("Microsoft YaHei UI", 14), compound="center")
        self.view.pack()
        btns = tk.Frame(left, bg="#0f1115")
        btns.pack(fill="x", pady=8)
        self.btn_start = tk.Button(btns, text="开启摄像头", font=f_cn, width=12, command=self.toggle_camera,
                                   bg="#3ecf8e", fg="#08130d", relief="flat")
        self.btn_start.pack(side="left", padx=4)
        self.btn_switch = tk.Button(btns, text="切换摄像头", font=f_cn, width=12, command=self.switch_camera,
                                    state="disabled", relief="flat")
        self.btn_switch.pack(side="left", padx=4)
        tk.Button(btns, text="上传图片", font=f_cn, width=12, command=self.open_image, relief="flat").pack(side="left", padx=4)
        self.status = tk.Label(left, text="", fg="#bbb", bg="#0f1115", font=("Microsoft YaHei UI", 10),
                               anchor="w", justify="left", wraplength=VIEW_W)
        self.status.pack(fill="x")

        right = tk.Frame(self.root, bg="#171a21", padx=16, pady=16)
        right.grid(row=0, column=1, padx=(0, 10), pady=10, sticky="ns")
        self.top_label = tk.Label(right, text="—", fg="#fff", bg="#171a21", font=("Microsoft YaHei UI", 26, "bold"))
        self.top_label.pack(anchor="w")
        self.top_conf = tk.Label(right, text="等待检测人脸", fg="#9aa", bg="#171a21", font=f_cn)
        self.top_conf.pack(anchor="w", pady=(0, 12))
        self.bars_frame = tk.Frame(right, bg="#171a21")
        self.bars_frame.pack(fill="x")
        self.rows = []
        self.meta = tk.Label(right, text="", fg="#778", bg="#171a21", font=("Microsoft YaHei UI", 9), justify="left")
        self.meta.pack(anchor="w", pady=(12, 0))

    def build_bars(self, names_zh):
        if [r[3] for r in self.rows] == names_zh:
            return
        for w in self.bars_frame.winfo_children():
            w.destroy()
        self.rows = []
        for i, n in enumerate(names_zh):
            lab = tk.Label(self.bars_frame, text=n, fg="#ddd", bg="#171a21", font=("Microsoft YaHei UI", 12), width=5, anchor="w")
            lab.grid(row=i, column=0, sticky="w", pady=4)
            pb = ttk.Progressbar(self.bars_frame, style="G.Horizontal.TProgressbar", length=220, maximum=100)
            pb.grid(row=i, column=1, padx=8)
            pct = tk.Label(self.bars_frame, text="0%", fg="#ddd", bg="#171a21", font=("Microsoft YaHei UI", 11), width=5, anchor="e")
            pct.grid(row=i, column=2)
            self.rows.append((lab, pb, pct, n))

    def set_status(self, t):
        self.status.config(text=t)

    # ---------- 模型（懒加载，停止/关闭时释放） ----------
    def ensure_model(self):
        if self.model is None:
            if self.model_dir is None:
                self.model_dir = find_model_dir()
            self.model = fer_core.EmotionModel(self.model_dir)
        if self.detector is None:
            self.detector = fer_core.FaceDetector(res_path("assets", "face_detection_yunet_2023mar.onnx"))

    def release_model(self):
        if self.model is not None:
            self.model.close()
        self.model = None
        self.detector = None
        gc.collect()

    # ---------- 摄像头 ----------
    def toggle_camera(self):
        if self.running:
            self.stop_camera()
            self.set_status("摄像头已关闭，模型已释放。")
        else:
            self.start_camera()

    def start_camera(self):
        self.stop_camera(release=False)
        self.set_status("正在加载模型并打开摄像头…")
        with self.lock:
            self.latest, self.msg = None, None
        self.btn_start.config(text="停止", state="normal")
        self.btn_switch.config(state="normal")
        self.running = True
        self.smoothed = None
        self.thread = threading.Thread(target=self.worker, args=(self.cam_index,), daemon=True)
        self.thread.start()

    def stop_camera(self, release=True):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=3)
            self.thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        with self.lock:
            self.latest = None
        if release:
            self.release_model()
        self.btn_start.config(text="开启摄像头", state="normal")
        self.btn_switch.config(state="disabled")

    def switch_camera(self):
        self.cam_index = (self.cam_index + 1) % 4
        self.start_camera()

    @staticmethod
    def open_capture(idx):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for be in backends:
            cap = cv2.VideoCapture(idx, be)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                ok, _ = cap.read()
                if ok:
                    return cap
            if cap is not None:
                cap.release()
        return None

    def worker(self, idx):
        try:
            self.ensure_model()
        except Exception as e:
            self.post_msg(f"模型加载失败：{e}", True)
            return
        cap = self.open_capture(idx)
        if cap is None and idx != 0:
            idx, self.cam_index = 0, 0
            cap = self.open_capture(0)
        if cap is None:
            self.post_msg("无法打开摄像头（请检查是否被其他程序占用，或在 Windows 设置中允许桌面应用访问相机）", True)
            return
        self.cap = cap
        self.post_msg(f"摄像头 {idx} 已开启 · 推理：{self.model.provider.replace('ExecutionProvider', '')}", False)
        period = 1.0 / TARGET_FPS
        last, fps = time.perf_counter(), 0.0
        try:
            self._loop(cap, period, last, fps)
        except Exception as e:
            if self.running:
                self.post_msg(f"运行出错：{e}", True)
        finally:
            cap.release()      # 线程结束时释放摄像头
            if self.cap is cap:
                self.cap = None

    def _loop(self, cap, period, last, fps):
        while self.running:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            frame = cv2.flip(frame, 1)       # 镜像显示（表情模型内部已做翻转 TTA，不影响结果）
            faces = self.detector.detect(frame)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            probs, label, box = None, None, None
            if faces:                          # 只有检测到人脸才跑表情模型
                box = faces[0]
                p = self.model.predict(rgb, box)
                self.smoothed = p if self.smoothed is None else SMOOTH * self.smoothed + (1 - SMOOTH) * p
                probs = self.smoothed
                k = int(np.argmax(probs))
                label = f"{self.model.classes_zh[k]} {round(probs[k] * 100)}%"
            else:
                self.smoothed = None
            img = annotate(rgb, box, label, self.font)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(1e-3, now - last)
            last = now
            self.post(img, probs, f"{fps:.0f} FPS · {len(faces)} 张人脸")
            dt = time.perf_counter() - t0
            if dt < period:
                time.sleep(period - dt)

    def post(self, img, probs, info):
        with self.lock:
            if self.running:
                self.latest = (img, probs, info)

    def post_msg(self, text, error):
        with self.lock:
            self.msg = (text, error)

    # ---------- 图片 ----------
    def open_image(self):
        path = filedialog.askopenfilename(title="选择图片", filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp"), ("所有文件", "*.*")])
        if not path:
            return
        if self.running:
            self.stop_camera(release=False)
        try:
            self.ensure_model()
            bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)   # 支持中文路径
            if bgr is None:
                raise ValueError("无法读取这张图片")
            faces = self.detector.detect(bgr, max_side=1280)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if not faces:
                self.show_image(Image.fromarray(rgb))
                self.update_bars(None)
                self.set_status("这张图片里没有检测到人脸。")
                return
            p = self.model.predict(rgb, faces[0])
            k = int(np.argmax(p))
            font = load_font(max(18, rgb.shape[1] // 28)) or self.font
            self.show_image(annotate(rgb, faces[0], f"{self.model.classes_zh[k]} {round(p[k] * 100)}%", font))
            self.update_bars(p)
            self.set_status(f"检测到 {len(faces)} 张人脸，显示最大的一张。")
        except Exception as e:
            self.set_status(f"出错：{e}")

    # ---------- 刷新界面（主线程） ----------
    def show_image(self, img):
        k = min(VIEW_W / img.width, VIEW_H / img.height)
        img = img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.BILINEAR)
        self.photo = ImageTk.PhotoImage(img)
        self.view.config(image=self.photo, text="", width=VIEW_W, height=VIEW_H)

    def update_bars(self, probs):
        if self.model is not None:
            self.build_bars(self.model.classes_zh)
        if probs is None:
            self.top_conf.config(text="未检测到人脸")
            return
        top = int(np.argmax(probs))
        for i, (lab, pb, pct, _) in enumerate(self.rows):
            pb["value"] = float(probs[i]) * 100
            pct.config(text=f"{round(float(probs[i]) * 100)}%")
            lab.config(fg="#3ecf8e" if i == top else "#ddd")
        self.top_label.config(text=f"{self.model.classes_zh[top]} · {self.model.classes[top]}")
        self.top_conf.config(text=f"置信度 {probs[top] * 100:.1f}%")

    def ui_tick(self):
        with self.lock:
            item, self.latest = self.latest, None
            msg, self.msg = self.msg, None
        if msg is not None:
            text, error = msg
            self.set_status(text)
            if error:
                self.running = False
                self.btn_start.config(text="开启摄像头", state="normal")
                self.btn_switch.config(state="disabled")
        if item is not None and self.running:
            img, probs, info = item
            if img is not None:
                self.show_image(img)
            self.update_bars(probs)
            self.meta.config(text=info)
        self.root.after(15, self.ui_tick)

    def on_close(self):
        self.stop_camera(release=True)
        self.root.destroy()


def selftest(out_path):
    """打包后自检：加载模型与人脸检测、跑一次推理，结果写入文件。"""
    lines = []
    try:
        md = find_model_dir()
        m = fer_core.EmotionModel(md)
        d = fer_core.FaceDetector(res_path("assets", "face_detection_yunet_2023mar.onnx"))
        img = np.full((480, 640, 3), 128, np.uint8)
        d.detect(img)
        p = m.predict(img, (220, 140, 200, 200))
        ok = len(p) == len(m.classes) and abs(float(p.sum()) - 1) < 1e-3
        lines.append(f"model_dir={md}\nprovider={m.provider}\ninputs={m.inputs}\nprobs={np.round(p, 4).tolist()}\nfont={'yes' if load_font(20) else 'no'}")
        lines.append("SELFTEST OK" if ok else "SELFTEST BAD OUTPUT")
        m.close()
    except Exception:
        import traceback
        lines.append(traceback.format_exc())
        lines.append("SELFTEST FAILED")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return 0 if lines[-1] == "SELFTEST OK" else 1


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--selftest":
        sys.exit(selftest(sys.argv[2]))
    root = tk.Tk()
    try:  # 窗口/任务栏图标（与 exe 图标相同）
        if sys.platform.startswith("win"):
            root.iconbitmap(default=res_path("assets", "icon.ico"))
        else:
            root.iconphoto(True, tk.PhotoImage(file=res_path("assets", "icon.png")))
    except Exception:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()

