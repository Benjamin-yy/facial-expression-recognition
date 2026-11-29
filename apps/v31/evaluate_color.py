"""Evaluate the exact shipped crop/inference implementation on predeclared colour videos."""
import json,sys,hashlib,platform,time,shutil
from pathlib import Path
import numpy as np,cv2
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
sys.path.insert(0,str(REPO/"apps/windows"))
from fer_core import EmotionModel,FaceDetector
from fetch_color import PROTOCOL
CLASSES=["anger","disgust","fear","happiness","sadness","surprise","neutral"]
def metrics(y,p):
    mat=np.zeros((7,7),np.int64)
    for a,b in zip(y,p):
        if b>=0:mat[a,b]+=1
    counts=np.bincount(y,minlength=7);tp=np.diag(mat)
    precision=tp/np.maximum(1,mat.sum(0));recall=tp/np.maximum(1,counts)
    f1=2*precision*recall/np.maximum(1e-12,precision+recall)
    return dict(examples=len(y),accuracy=float(tp.sum()/len(y)),macro_f1=float(f1.mean()),
        counts=counts.tolist(),per_class_recall=recall.tolist(),per_class_f1=f1.tolist(),confusion=mat.tolist(),
        no_face_failures=sum(v<0 for v in p))
def main():
    manifest=json.loads((ROOT/"color_data/manifest.json").read_text())
    assert manifest["protocol"]==PROTOCOL
    detector=FaceDetector(str(REPO/"apps/windows/assets/face_detection_yunet_2023mar.onnx"))
    samples=[]
    for entry in manifest["entries"]:
        frames=np.load(ROOT/"color_data"/(Path(entry["name"]).stem+".npz"))["frames"]
        boxes=[(detector.detect(bgr) or [None])[0] for bgr in frames]
        samples.append((entry,frames,boxes))
    paths={"mbf":ROOT/"candidates/mbf","mobilevit":ROOT/"candidates/mobilevit",
        "v3.0-CMNet":REPO/"docs/model/v30/cmnet-affectnet7","v3.0-SWSL":REPO/"docs/model/v30/lowres"}
    results={};predictions={}
    for name,folder in paths.items():
        model=EmotionModel(str(folder),prefer_gpu=False);records=[];times=[]
        for entry,frames,boxes in samples:
            probs=[]
            for bgr,box in zip(frames,boxes):
                if box is not None:
                    start=time.perf_counter()
                    probs.append(model.predict(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),box))
                    times.append((time.perf_counter()-start)*1000)
            records.append(dict(name=entry["name"],actor=entry["actor"],truth=entry["label"],
                predicted=int(np.mean(probs,axis=0).argmax()) if probs else -1,detected_frames=len(probs)))
        predictions[name]=records
        results[name]={}
        for split,actors in [("selection",PROTOCOL["selection_actors"]),("test",PROTOCOL["test_actors"])]:
            r=[x for x in records if x["actor"] in actors]
            results[name][split]=metrics([x["truth"] for x in r],[x["predicted"] for x in r])
        results[name]["pipeline_cpu_median_ms"]=float(np.median(times));results[name]["pipeline_cpu_p95_ms"]=float(np.percentile(times,95))
        print("COLOR_MODEL_RESULT",name,json.dumps(results[name]),flush=True);model.close()
    # Model selection reads selection actors only; exact threshold declared in fetch_color.py.
    best=max(["mbf","mobilevit"],key=lambda n:results[n]["selection"]["macro_f1"])
    chosen="mbf" if results["mbf"]["selection"]["macro_f1"]>=results[best]["selection"]["macro_f1"]-.02 else best
    # This audit reports holdout, not a universal deployment accuracy or a claim of no overlap in any pretraining corpus.
    report=dict(protocol=PROTOCOL,classes=CLASSES,selection=chosen,results=results,
        training_performed=False,calibration_performed=False,historical_b0_b2_scores_used=False,
        runtime=dict(python=platform.python_version(),platform=platform.platform(),opencv=cv2.__version__),
        limitations=["Controlled acted videos, not unconstrained phone footage.",
            "Clip labels evaluated by mean probabilities from three fixed frames; frames are correlated, so clips are the reporting unit.",
            "Upstream weight provenance is pinned; all upstream pretraining overlap cannot be exhaustively audited.",
            "Official AffectNet/RAF-DB evaluation not performed: authorized data not available.",
            "No physical Android device measurements."],
        manifest_sha256=hashlib.sha256((ROOT/"color_data/manifest.json").read_bytes()).hexdigest())
    (ROOT/"color-audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (ROOT/"color-predictions.json").write_text(json.dumps(predictions,indent=2),encoding="utf-8")
    # Raw video/frame data are excluded from release model artifacts.
    dest=ROOT/"model";dest.mkdir(exist_ok=True)
    (dest/"shared").mkdir(exist_ok=True)
    shutil.copy2(ROOT/"candidates"/chosen/"emotion.onnx",dest/"shared/emotion.onnx")
    cfg=json.loads((ROOT/"candidates"/chosen/"config.json").read_text(encoding="utf-8"))
    cfg["model_file"]="../shared/emotion.onnx"
    for preset in ["balanced","fast"]:
        folder=dest/preset;folder.mkdir(exist_ok=True)
        (folder/"config.json").write_text(json.dumps(dict(cfg,preset=preset),ensure_ascii=False,indent=2),encoding="utf-8")
    for src,name in [(ROOT/"color-audit.json","color-audit.json"),(ROOT/"color-predictions.json","color-predictions.json"),
        (ROOT/"color_data/manifest.json","color-manifest.json"),(ROOT/"candidates/conversion.json","conversion.json"),
        (ROOT/"candidates/EmotiEffLib-LICENSE.txt","EmotiEffLib-LICENSE.txt")]:shutil.copy2(src,dest/name)
    notice="EmotiEffLib pretrained "+cfg["name"]+"\nSource: "+cfg["source"]+"\nUpstream commit: "+cfg["upstream_commit"]+"\nApache-2.0; see EmotiEffLib-LICENSE.txt.\nModified by EmoNexus: discarded contempt/valence/arousal outputs, canonical seven-class Softmax, float16 weight storage with float32 inference. No training.\nResearch: Savchenko et al., CVPRW 2024, Leveraging Pre-trained Multi-task Deep Models for Trustworthy Facial Analysis in Affective Behaviour Analysis In-the-Wild; EmotiEffLib, ACM Multimedia 2026.\nRAVDESS evaluation only: Livingstone & Russo (2018), DOI 10.5281/zenodo.1188976, CC BY-NC-SA 4.0. No dataset images/videos included.\n"
    (dest/"NOTICE.txt").write_text(notice,encoding="utf-8")
    print("V31_COLOR_AUDIT_BEGIN");print(json.dumps(report,indent=2));print("V31_COLOR_AUDIT_END",flush=True)
if __name__=="__main__":main()
