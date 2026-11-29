"""Reuse already verified weights only when every builder source blob is identical."""
import hashlib,json,os,subprocess
from pathlib import Path
OLD_RUN=46228063987
OLD_SHA="983d6f41c35b31d2085c5ab0ab2ebbd41e38d563"
def api(path):
    return json.loads(subprocess.check_output(["gh","api","repos/"+os.environ["GITHUB_REPOSITORY"]+"/"+path]))
def main():
    run=api(f"actions/runs/{OLD_RUN}");assert run["head_sha"]==OLD_SHA
    assert any(j["name"]=="models" and j["conclusion"]=="success" for j in api(f"actions/runs/{OLD_RUN}/jobs")["jobs"])
    old={x["path"]:x["sha"] for x in api(f"git/trees/{OLD_SHA}?recursive=1")["tree"]}
    new={x["path"]:x["sha"] for x in api("git/trees/"+os.environ["GITHUB_SHA"]+"?recursive=1")["tree"]}
    for file in ["prepare_models.py","prepare_cmnet.py","prepare_lowres.py","prepare_release_models.py","evaluate_models.py"]:
        path="apps/v30/"+file;assert old[path]==new[path],path
    root=Path("apps/v30/model").resolve()
    report=json.loads((root/"accuracy.json").read_text())
    assert report["examples"]==3589 and report["historical_b0_b2_scores_used"] is False
    expected=["anger","disgust","fear","happiness","sadness","surprise","neutral"]
    for profile,result in [("balanced","CMNet-AffectNet7"),("fast","SWSL-LowResolution")]:
        cfg=json.loads((root/profile/"config.json").read_text())
        path=(root/profile/cfg["model_file"]).resolve();assert path.is_relative_to(root)
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual==cfg["sha256"]==report["results"][result]["onnx_sha256"]
        assert cfg["classes"]==expected and cfg["training_performed"] is False
    print("MODEL_SOURCE_BLOBS, INFERENCE_WEIGHTS AND COMPLETE HELD-OUT REPORT: VERIFIED")
if __name__=="__main__":main()
