"""Additional licensed 2026-toolkit candidate. Selection actors only determine eligibility."""
import sys,json,time,hashlib
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
sys.path.insert(0,str(REPO/"apps/windows"))
from fer_core import EmotionModel,FaceDetector
from evaluate_color import metrics
from fetch_color import PROTOCOL
m=EmotionModel(str(REPO/"apps/v30/model/balanced"),prefer_gpu=False)
detector=FaceDetector(str(REPO/"apps/windows/assets/face_detection_yunet_2023mar.onnx"))
manifest=json.loads((ROOT/"color_data/manifest.json").read_text())
records=[]
for entry in manifest["entries"]:
    if entry["actor"] not in PROTOCOL["selection_actors"]:continue
    frames=np.load(ROOT/"color_data"/(Path(entry["name"]).stem+".npz"))["frames"];probs=[]
    for bgr in frames:
        boxes=detector.detect(bgr)
        if boxes:probs.append(m.predict(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),boxes[0]))
    records.append(dict(name=entry["name"],actor=entry["actor"],truth=entry["label"],predicted=int(np.mean(probs,axis=0).argmax()) if probs else -1))
result=metrics([x["truth"] for x in records],[x["predicted"] for x in records])
out=dict(model="LibreFace 2.0 RepVGG",license="USC educational, research and non-profit",selection=result,
    holdout_tested=False,source="ihp-lab/LibreFace @ b98b2598f2ef14979f17a71b8fd280326d4d9748",
    explanation="Additional candidate screened on actors 01-08 only, after the original comparison. Original holdout scores are not used to rank this candidate.")
(ROOT/"libre-selection.json").write_text(json.dumps(out,indent=2))
print("LIBRE_SELECTION_RESULT",json.dumps(out),flush=True)
