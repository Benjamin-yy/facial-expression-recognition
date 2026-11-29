"""Screen fixed equal-weight fusion on selection actors only, with no learned parameters."""
import sys,json
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
sys.path.insert(0,str(REPO/"apps/windows"))
from fer_core import EmotionModel,FaceDetector
from evaluate_color import metrics
from fetch_color import PROTOCOL
models={n:EmotionModel(str(ROOT/"candidates"/n),prefer_gpu=False) for n in ["mbf","mobilevit"]}
detector=FaceDetector(str(REPO/"apps/windows/assets/face_detection_yunet_2023mar.onnx"))
manifest=json.loads((ROOT/"color_data/manifest.json").read_text())
records=[]
for entry in manifest["entries"]:
    if entry["actor"] not in PROTOCOL["selection_actors"]:continue
    frames=np.load(ROOT/"color_data"/(Path(entry["name"]).stem+".npz"))["frames"];probs=[]
    for bgr in frames:
        boxes=detector.detect(bgr)
        if boxes:
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            probs.append(np.mean([m.predict(rgb,boxes[0]) for m in models.values()],axis=0))
    records.append(dict(name=entry["name"],actor=entry["actor"],truth=entry["label"],predicted=int(np.mean(probs,axis=0).argmax()) if probs else -1))
result=metrics([x["truth"] for x in records],[x["predicted"] for x in records])
out=dict(model="Fixed equal-weight MobileViT + MobileFaceNet fusion",selection=result,
    holdout_tested=False,license="Apache-2.0",training_performed=False,weights_learned=False,
    scope="Additional selection-only comparison; no holdout-based fusion weight tuning.")
(ROOT/"ensemble-selection.json").write_text(json.dumps(out,indent=2))
print("ENSEMBLE_SELECTION_RESULT",json.dumps(out),flush=True)
