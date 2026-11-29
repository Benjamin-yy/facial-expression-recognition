"""表情识别核心：读取 model/config.json + emotion.onnx，YuNet 人脸检测，预处理与网页版 docs/app.js 保持一致。

换模型只需替换 model/ 目录下的 emotion.onnx 和 config.json，无需改代码。
config.json 支持的字段（除 inputs/classes 外都可省略）：
  inputs:      [{"name": "input_224", "size": 224}, ...]   多输入（集成模型）时每个输入各裁一次
  output:      输出名，默认 "probs"
  classes:     类别英文名，顺序与模型输出一致
  classes_zh:  可选，中文名（否则按内置对照表）
  mean / std:  可选，默认 ImageNet
  crop_scale:  可选，人脸框放大比例，默认 1.15
  apply_softmax: 可选，输出是 logits 时设为 true
"""
import gc
import json
import os

import cv2
import numpy as np

ZH = {"happy": "开心", "happiness": "开心", "sad": "悲伤", "sadness": "悲伤", "anger": "生气", "angry": "生气", "fear": "恐惧",
      "surprise": "惊讶", "disgust": "厌恶", "contempt": "轻蔑", "neutral": "平静"}
DEF_MEAN = [0.485, 0.456, 0.406]
DEF_STD = [0.229, 0.224, 0.225]


class EmotionModel:
    def __init__(self, model_dir, prefer_gpu=True):
        import onnxruntime as ort
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self.cfg = cfg
        self.model_dir = model_dir
        self.prefer_gpu = prefer_gpu
        self._fallback = None
        self.classes = list(cfg["classes"])
        from emotion_session import CLASSES
        if self.classes != CLASSES: raise ValueError("Seven-class contract required")
        zh = cfg.get("classes_zh")
        self.classes_zh = list(zh) if zh else [ZH.get(c, c) for c in self.classes]
        self.output = cfg.get("output", "probs")
        self.mean = np.array(cfg.get("mean", DEF_MEAN), np.float32).reshape(3, 1, 1)
        self.std = np.array(cfg.get("std", DEF_STD), np.float32).reshape(3, 1, 1)
        self.crop_scale = float(cfg.get("crop_scale", 1.15))
        self.apply_softmax = bool(cfg.get("apply_softmax", False))
        inputs = cfg.get("inputs") or [{"name": cfg.get("input", "input_224"), "size": cfg.get("size", 224)}]

        path = self.path = os.path.join(model_dir, cfg.get("model_file", "emotion.onnx"))
        avail = ort.get_available_providers()
        tried = []
        if prefer_gpu and "DmlExecutionProvider" in avail:
            tried.append(["DmlExecutionProvider", "CPUExecutionProvider"])
        tried.append(["CPUExecutionProvider"])
        self.sess, err = None, None
        for prov in tried:
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            if prov[0] == "DmlExecutionProvider":
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            try:
                self.sess = ort.InferenceSession(path, so, providers=prov)
                self.provider = prov[0]
                break
            except Exception as e:  # DirectML 不可用时回退 CPU
                err = e
        if self.sess is None:
            raise err

        # 输入名与模型不一致时（只有一个输入），以模型实际输入名为准
        names = [i.name for i in self.sess.get_inputs()]
        if not all(i["name"] in names for i in inputs) and len(names) == 1:
            shp = self.sess.get_inputs()[0].shape
            size = shp[-1] if isinstance(shp[-1], int) else int(inputs[0]["size"])
            inputs = [{"name": names[0], "size": size}]
        self.inputs = [(i["name"], int(i["size"])) for i in inputs]
        outs = [o.name for o in self.sess.get_outputs()]
        if self.output not in outs:
            self.output = outs[0]

    # 正方形裁剪：中心 = 人脸框中心，边长 = max(w,h) * crop_scale，越界部分补黑（与网页 canvas 行为一致）
    def _crop(self, rgb, box, size):
        align = self.cfg.get("align", False)
        if align == "rotate" and len(box) > 5:
            # v2.2: level the eyes with the 5 landmarks, keep the face-box square crop (crop_scale margin)
            pts = np.asarray(box[5], np.float32).reshape(5, 2)
            eyes = pts[:2][np.argsort(pts[:2, 0])]
            angle = float(np.degrees(np.arctan2(eyes[1, 1] - eyes[0, 1], eyes[1, 0] - eyes[0, 0])))
            if abs(angle) < 45:
                x, y, w, h = box[:4]
                cx, cy = x + w / 2.0, y + h / 2.0
                side = max(w, h) * self.crop_scale
                m = cv2.getRotationMatrix2D((cx, cy), angle, size / side)
                m[0, 2] += size / 2.0 - cx
                m[1, 2] += size / 2.0 - cy
                interp = cv2.INTER_AREA if side > 2 * size else cv2.INTER_LINEAR
                return cv2.warpAffine(rgb, m, (size, size), flags=interp, borderMode=cv2.BORDER_CONSTANT)
        if align is True and len(box) > 5:
            points = np.asarray(box[5], np.float32).reshape(5, 2)
            # YuNet: two eyes, nose, two mouth corners. Sort pairs in image coordinates.
            points[:2] = points[:2][np.argsort(points[:2, 0])]
            points[3:] = points[3:][np.argsort(points[3:, 0])]
            target = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                               [41.5493,92.3655],[70.7299,92.2041]],np.float32) * (size/112.0)
            transform, _ = cv2.estimateAffinePartial2D(points, target, method=cv2.LMEDS)
            if transform is not None and np.isfinite(transform).all():
                return cv2.warpAffine(rgb, transform, (size,size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        x, y, w, h = box[:4]
        cx, cy = x + w / 2.0, y + h / 2.0
        side = max(w, h) * self.crop_scale
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
        s = max(1, int(round(side)))
        H, W = rgb.shape[:2]
        out = np.zeros((s, s, 3), np.uint8)
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + s), min(H, y0 + s)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
        interp = cv2.INTER_AREA if s > size else cv2.INTER_LINEAR
        return cv2.resize(out, (size, size), interpolation=interp)

    def predict(self, rgb, box):
        adaptive=self.cfg.get("adaptive_min_face",0)
        low_detail=adaptive and max(box[2],box[3])<adaptive
        if adaptive and not low_detail:
            x,y,w,h=box[:4];height,width=rgb.shape[:2]
            xs=np.clip(np.linspace(x+w*.25,x+w*.75,3).astype(int),0,width-1)
            ys=np.clip(np.linspace(y+h*.25,y+h*.75,3).astype(int),0,height-1)
            colors=rgb[np.ix_(ys,xs)]
            low_detail=float((colors.max(2)-colors.min(2)).mean())<8
        if adaptive and low_detail:
            if self._fallback is None:
                self._fallback = EmotionModel(os.path.join(os.path.dirname(self.model_dir),"fast"),self.prefer_gpu)
            return self._fallback.predict(rgb,box)
        feeds = {}
        for name, size in self.inputs:
            c = self._crop(rgb, box, size).astype(np.float32).transpose(2, 0, 1) / 255.0
            feeds[name] = ((c - self.mean) / self.std)[None].astype(np.float32)
        try:
            p = self.sess.run([self.output], feeds)[0][0]
            if self.cfg.get("tta_flip"):
                other={name:np.ascontiguousarray(value[:,:,:,::-1]) for name,value in feeds.items()}
                p=(p+self.sess.run([self.output],other)[0][0])*.5
        except Exception:
            if self.provider == "CPUExecutionProvider":
                raise
            # GPU（DirectML）推理出错时退回 CPU 再跑一次
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            self.sess = ort.InferenceSession(self.path, so, providers=["CPUExecutionProvider"])
            self.provider = "CPUExecutionProvider"
            p = self.sess.run([self.output], feeds)[0][0]
            if self.cfg.get("tta_flip"):
                other={name:np.ascontiguousarray(value[:,:,:,::-1]) for name,value in feeds.items()}
                p=(p+self.sess.run([self.output],other)[0][0])*.5
        p = np.asarray(p, np.float64)
        if p.shape != (len(self.classes),) or not np.isfinite(p).all():
            raise ValueError("Model class count or output values do not match config.json")
        if self.apply_softmax:
            p = np.exp(p - p.max()); p /= p.sum()
        if np.any(p < 0) or p.sum() <= 0:
            raise ValueError("Model must return probabilities; set apply_softmax for logits")
        p /= p.sum()
        return p

    def close(self):
        if self._fallback is not None:
            self._fallback.close();self._fallback = None
        if getattr(self, "sess", None) is not None:
            del self.sess
            self.sess = None



class FaceDetector:
    """OpenCV YuNet（约 230 KB），返回 [(x, y, w, h, score), ...]，按面积从大到小。"""

    def __init__(self, path, score=0.6):
        self.det = cv2.FaceDetectorYN.create(path, "", (320, 320), score, 0.3, 5000)

    def detect(self, bgr, max_side=640):
        H, W = bgr.shape[:2]
        k = min(1.0, max_side / float(max(H, W)))
        img = cv2.resize(bgr, (max(1, int(W * k)), max(1, int(H * k))), interpolation=cv2.INTER_AREA) if k < 1 else bgr
        self.det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self.det.detect(img)
        res = []
        if faces is not None:
            for f in faces:
                x, y, w, h = (float(v) / k for v in f[:4])
                res.append((x, y, w, h, float(f[-1]), (f[4:14].reshape(5,2) / k).tolist()))
        res.sort(key=lambda r: r[2] * r[3], reverse=True)
        return res
