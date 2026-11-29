"""Release models are downloaded pretrained checkpoints; no training or fitted calibration."""
import json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    os.environ["CMNET_RELEASE"]="1"
    from prepare_cmnet import main as cmnet
    from prepare_lowres import main as lowres
    cmnet();lowres()
    root=ROOT/"model"
    natural=json.loads((root/"cmnet-affectnet7/config.json").read_text(encoding="utf-8"))
    compact=json.loads((root/"lowres/config.json").read_text(encoding="utf-8"))
    for preset,cfg,file in [("balanced",natural,"../cmnet-affectnet7/emotion.onnx"),("fast",compact,"../lowres/emotion.onnx")]:
        dest=root/preset;dest.mkdir(exist_ok=True)
        cfg=dict(cfg,version="3.0",preset=preset,model_file=file,adaptive_min_face=112 if preset=="balanced" else 0,tta_flip=False)
        (dest/"config.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
    attribution={"research_model":"CMNet (IEEE TIP 2026, doi:10.1109/TIP.2026.3688163)","research_source":natural["source"],"research_upstream":natural["upstream_commit"],
                 "low_resolution_model":"SWSL ResNet-18 (external FER2013 checkpoint; not a new 2026 architecture)","low_resolution_source":compact["source"],
                 "routing":"Smart mode uses CMNet for detailed colour faces and SWSL for faces below112 pixels or near-grayscale crops. Power-saving mode uses SWSL only.",
                 "training_performed":False,"classes":natural["classes"],"onnx_sha256":{"cmnet":natural["sha256"],"lowres":compact["sha256"]}}
    (root/"attribution.json").write_text(json.dumps(attribution,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(attribution,indent=2))
if __name__=="__main__":main()
