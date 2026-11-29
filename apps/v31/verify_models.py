"""Assemble explicit accuracy/power profiles using selection actors only."""
import json,hashlib,os,subprocess,sys,shutil
from pathlib import Path
import numpy as np,onnxruntime as ort
ROOT=Path(__file__).resolve().parent;MODEL=ROOT/"model"
CLASSES=["anger","disgust","fear","happiness","sadness","surprise","neutral"]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    if os.environ.get("AUDIT_RUN"):
        repo=os.environ["GITHUB_REPOSITORY"];run=os.environ["AUDIT_RUN"];sha=os.environ["AUDIT_SHA"]
        data=json.loads(subprocess.check_output(["gh","api",f"repos/{repo}/actions/runs/{run}"]))
        assert data["head_sha"]==sha and data["conclusion"]=="success"
        paths=["apps/v31/prepare_models.py","apps/v31/fetch_color.py","apps/v31/evaluate_color.py"]
        def tree(ref):return {x["path"]:x["sha"] for x in json.loads(subprocess.check_output(["gh","api",f"repos/{repo}/git/trees/{ref}?recursive=1"]))["tree"]}
        old,new=tree(sha),tree(os.environ["GITHUB_SHA"])
        assert all(old[p]==new[p] for p in paths),"Audit source changed; rebuild the audit."
    report=json.loads((MODEL/"color-audit.json").read_text())
    assert report["training_performed"] is False and report["calibration_performed"] is False
    assert report["historical_b0_b2_scores_used"] is False
    protocol=json.loads((MODEL/"color-manifest.json").read_text())["protocol"]
    assert report["protocol"]==protocol
    assert protocol["expected_clips"]==312 and protocol["expected_test_clips"]==208
    assert set(protocol["selection_actors"]).isdisjoint(protocol["test_actors"])
    conversion=json.loads((MODEL/"conversion.json").read_text())
    # User requested accuracy priority while data download was still running.
    # Deployment now uses the highest selection macro-F1, with byte size breaking exact ties only.
    quality=max(["mbf","mobilevit"],key=lambda n:(report["results"][n]["selection"]["macro_f1"],-conversion[n]["bytes"]))
    profiles={"balanced":quality,"fast":"mbf"}
    for obsolete in ["shared","models"]:
        folder=MODEL/obsolete
        if folder.exists():shutil.rmtree(folder)
    so=ort.SessionOptions();so.intra_op_num_threads=2
    fixtures={};hashes={};model_bytes=0;licenses=[]
    for name in sorted(set(profiles.values())):
        src=ROOT/"candidates"/name
        assert digest(src/"emotion.onnx")==conversion[name]["converted_sha256"]
        assert conversion[name]["reference_max_abs_error"]<.004
        dest=MODEL/"models"/name;dest.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src/"emotion.onnx",dest/"emotion.onnx")
        hashes[name]=digest(dest/"emotion.onnx");model_bytes+=(dest/"emotion.onnx").stat().st_size
    for preset,name in profiles.items():
        cfg=json.loads((ROOT/"candidates"/name/"config.json").read_text(encoding="utf-8"))
        cfg["model_file"]=f"../models/{name}/emotion.onnx";cfg["preset"]=preset
        cfg["android_accelerators"]=["cpu"]
        assert cfg["classes"]==CLASSES and cfg["sha256"]==hashes[name]
        assert cfg["license"]=="Apache-2.0" and cfg["adaptive_min_face"]==0 and cfg["tta_flip"] is False
        assert report["results"][name]["test"]["examples"]==208
        folder=MODEL/preset;folder.mkdir(exist_ok=True)
        (folder/"config.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
        licenses.append(dict(preset=preset,name=cfg["name"],source=cfg["source"],source_sha256=cfg["source_sha256"]))
        size=cfg["inputs"][0]["size"]
        sess=ort.InferenceSession(str(MODEL/"models"/name/"emotion.onnx"),so,providers=["CPUExecutionProvider"])
        mean=np.array(cfg["mean"],np.float32).reshape(1,3,1,1);std=np.array(cfg["std"],np.float32).reshape(1,3,1,1)
        fixtures[preset]=[]
        for rgb in [[140,110,90],[20,150,220],[0,0,0]]:
            pixels=np.array(rgb,np.float32).reshape(1,3,1,1)/255
            x=np.broadcast_to((pixels-mean)/std,(1,3,size,size)).copy()
            y=sess.run(["probs"],{"input":x})[0][0]
            assert y.shape==(7,) and np.isfinite(y).all() and (y>=0).all() and abs(y.sum()-1)<1e-5
            fixtures[preset].append(dict(rgb=rgb,probs=y.tolist()))
    assert len(list(MODEL.rglob("*.onnx")))==len(set(profiles.values()))
    license_raw=(MODEL/"EmotiEffLib-LICENSE.txt").read_bytes()
    assert hashlib.sha1(f"blob {len(license_raw)}\0".encode()+license_raw).hexdigest()=="261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64"
    (MODEL/"native-fixtures.json").write_text(json.dumps(fixtures,indent=2),encoding="utf-8")
    pred=json.loads((MODEL/"color-predictions.json").read_text())
    byname={n:{x["name"]:x for x in p if x["actor"] in protocol["test_actors"]} for n,p in pred.items()}
    comparison={}
    for name in sorted(set(profiles.values())):
        deltas=[]
        for actor in protocol["test_actors"]:
            rows=[x for x in byname[name].values() if x["actor"]==actor]
            assert len(rows)==13
            deltas.append(np.mean([int(x["predicted"]==x["truth"])-int(byname["v3.0-CMNet"][x["name"]]["predicted"]==x["truth"]) for x in rows]))
        rng=np.random.default_rng(3101);boot=np.mean(rng.choice(deltas,size=(10000,len(deltas)),replace=True),axis=1)
        comparison[name]=dict(difference_vs_v30_cmnet=float(np.mean(deltas)),actor_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
    verification=dict(profiles=profiles,model_sha256=hashes,bytes_total=model_bytes,license="Apache-2.0",
        deployment_selection_policy="Highest selection-actor macro-F1; exact ties prefer fewer bytes. Fast uses MBF. No holdout-driven selection.",
        original_audit_selection=report["selection"],holdout_examples=208,
        holdout_results={n:report["results"][n]["test"] for n in sorted(set(profiles.values()))},
        comparison_vs_v30_cmnet=comparison,no_training=True,no_heuristic_routing=True,physical_phone_tested=False)
    (MODEL/"verification.json").write_text(json.dumps(verification,indent=2),encoding="utf-8")
    (MODEL/"attribution.json").write_text(json.dumps(licenses,indent=2),encoding="utf-8")
    notice="EmoNexus 3.1 contains official EmotiEffLib pretrained ONNX weights. Apache-2.0: see EmotiEffLib-LICENSE.txt.\n"+json.dumps(licenses,indent=2)+"\nUpstream commit: 8de2d590c5d6174cd6c381848db64da54daff46f.\nModifications: canonical seven-class Gather/Softmax, exclusion of contempt and valence/arousal, float16 weight storage and float32 computation. No fitting or training.\nResearch: Savchenko et al., CVPRW 2024, Leveraging Pre-trained Multi-task Deep Models for Trustworthy Facial Analysis in Affective Behaviour Analysis In-the-Wild; EmotiEffLib, ACM Multimedia 2026.\nRAVDESS: Livingstone & Russo (2018), DOI 10.5281/zenodo.1188976, CC BY-NC-SA 4.0; evaluation only, no dataset frames/videos bundled, no training.\n"
    (MODEL/"NOTICE.txt").write_text(notice,encoding="utf-8")
    print("MODEL_LICENSE_SEVEN_OUTPUT_SOURCE_EQUIVALENCE_AND_COLOR_HOLDOUT_VERIFIED",json.dumps(verification),flush=True)
if __name__=="__main__":main()
