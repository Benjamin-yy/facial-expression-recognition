"""对图片 / 摄像头做表情识别。
用法:
  python src/predict.py --image path/to/photo.jpg [--save out.jpg]
  python src/predict.py --webcam
"""
import argparse, os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from model import EmotionCNN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class EmotionRecognizer:
    def __init__(self, weights=os.path.join(ROOT, "models", "best_model.pt")):
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.model = EmotionCNN(); self.model.load_state_dict(ck["model"]); self.model.eval()
        self.mean, self.std, self.classes = ck["mean"], ck["std"], ck["classes"]
        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    @torch.no_grad()
    def classify_face(self, gray_face):
        f = cv2.resize(gray_face, (48, 48)).astype(np.float32) / 255.0
        x = torch.from_numpy((f - self.mean) / self.std)[None, None]
        prob = (self.model(x).softmax(1) + self.model(x.flip(3)).softmax(1)) / 2
        return prob[0].numpy()

    def predict(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        results = []
        for (x, y, w, h) in faces:
            p = self.classify_face(gray[y:y + h, x:x + w])
            results.append({"box": (int(x), int(y), int(w), int(h)),
                            "emotion": self.classes[int(p.argmax())], "confidence": float(p.max()),
                            "probs": dict(zip(self.classes, map(float, p)))})
        return results

    @staticmethod
    def draw(bgr, results):
        for r in results:
            x, y, w, h = r["box"]
            cv2.rectangle(bgr, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.putText(bgr, f'{r["emotion"]} {r["confidence"]:.0%}', (x, max(y - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
        return bgr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image"); ap.add_argument("--save"); ap.add_argument("--webcam", action="store_true")
    a = ap.parse_args(); rec = EmotionRecognizer()
    if a.image:
        img = cv2.imread(a.image); res = rec.predict(img)
        if not res: print("未检测到人脸")
        for r in res: print(r["emotion"], f'{r["confidence"]:.2%}', r["box"])
        if a.save: cv2.imwrite(a.save, rec.draw(img, res))
    elif a.webcam:
        cap = cv2.VideoCapture(0)
        while True:
            ok, frame = cap.read()
            if not ok: break
            cv2.imshow("Facial Expression Recognition (q to quit)", rec.draw(frame, rec.predict(frame)))
            if cv2.waitKey(1) & 0xFF == ord("q"): break
        cap.release(); cv2.destroyAllWindows()
    else:
        ap.print_help()

if __name__ == "__main__":
    main()
