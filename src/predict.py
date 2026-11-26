"""本地推理: 图片或电脑摄像头。
  python src/predict.py --image face.jpg --save out.jpg
  python src/predict.py --webcam
"""
import argparse, os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from model import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZH = {"anger": "生气", "contempt": "轻蔑", "disgust": "厌恶", "fear": "恐惧", "happy": "开心", "neutral": "平静", "sad": "悲伤", "surprise": "惊讶"}

class EmotionRecognizer:
    def __init__(self, weights=os.path.join(ROOT, "models", "best_model.pt")):
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.model = build_model(pretrained=False); self.model.load_state_dict(ck["model"]); self.model.eval()
        self.classes = ck["classes"]; self.mean = np.array(ck["mean"]); self.std = np.array(ck["std"])
        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    @torch.no_grad()
    def classify(self, bgr, box, scale=1.15):
        x, y, w, h = box; cx, cy = x + w / 2, y + h / 2; s = max(w, h) * scale
        x0, y0 = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
        face = bgr[y0:int(cy + s / 2), x0:int(cx + s / 2)]
        rgb = cv2.cvtColor(cv2.resize(face, (96, 96)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(((rgb - self.mean) / self.std).transpose(2, 0, 1)).float()[None]
        return ((self.model(t).softmax(1) + self.model(t.flip(3)).softmax(1)) / 2)[0].numpy()

    def predict(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        res = []
        for box in self.detector.detectMultiScale(gray, 1.1, 5, minSize=(48, 48)):
            p = self.classify(bgr, box); k = int(p.argmax())
            res.append({"box": tuple(int(v) for v in box), "emotion": self.classes[k], "confidence": float(p[k]),
                        "probs": dict(zip(self.classes, map(float, p)))})
        return res

    @staticmethod
    def draw(img, res):
        for r in res:
            x, y, w, h = r["box"]; cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.putText(img, f'{r["emotion"]} {r["confidence"]:.0%}', (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 200, 0), 2)
        return img

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--image"); ap.add_argument("--save"); ap.add_argument("--webcam", action="store_true")
    a = ap.parse_args(); rec = EmotionRecognizer()
    if a.image:
        img = cv2.imread(a.image); res = rec.predict(img)
        if not res: print("未检测到人脸")
        for r in res: print(r["emotion"], ZH[r["emotion"]], f'{r["confidence"]:.1%}', r["box"])
        if a.save: cv2.imwrite(a.save, rec.draw(img, res))
    elif a.webcam:
        cap = cv2.VideoCapture(0)
        while True:
            ok, f = cap.read()
            if not ok: break
            cv2.imshow("Facial Expression Recognition (q to quit)", rec.draw(f, rec.predict(f)))
            if cv2.waitKey(1) & 0xFF == ord("q"): break
        cap.release(); cv2.destroyAllWindows()
    else: ap.print_help()

if __name__ == "__main__":
    main()
