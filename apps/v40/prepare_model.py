"""Assemble the single EmoNexus 4.0 model package from the published 3.1 fast model, byte for byte.

No training, fine-tuning, calibration, quantisation or conversion happens here: the 3.1 fast
(EmotiEffLib MobileFaceNet) ONNX file and its config.json are copied unchanged and verified.
"""
import hashlib, json, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs/model/v31"
OUT = Path(__file__).resolve().parent / "model"
SHA = "32bb1c7293e407c8814adbdf3557eb88587afefd2f5128f0c433405fa8a3f07c"
SOURCE_SHA = "0323ace52ea6dbe9aa4a909d20933f7b8629c3fb41249e338f4316abf2a4828c"
LICENSE_BLOB = "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64"
CLASSES = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    cfg_raw = (SRC / "fast/config.json").read_bytes()
    cfg = json.loads(cfg_raw)
    assert cfg["preset"] == "fast" and cfg["name"] == "EmotiEffLib MobileFaceNet", cfg["name"]
    assert cfg["model_file"] == "../models/mbf/emotion.onnx" and cfg["inputs"] == [{"name": "input", "size": 112}]
    assert cfg["classes"] == CLASSES and cfg["sha256"] == SHA and cfg["source_sha256"] == SOURCE_SHA
    model = SRC / "models/mbf/emotion.onnx"
    assert sha(model) == SHA, "3.1 fast model changed"
    lic = (SRC / "EmotiEffLib-LICENSE.txt").read_bytes()
    assert hashlib.sha1(f"blob {len(lic)}\0".encode() + lic).hexdigest() == LICENSE_BLOB
    if OUT.exists(): shutil.rmtree(OUT)
    (OUT / "fast").mkdir(parents=True); (OUT / "models/mbf").mkdir(parents=True)
    (OUT / "fast/config.json").write_bytes(cfg_raw)
    shutil.copyfile(model, OUT / "models/mbf/emotion.onnx")
    (OUT / "EmotiEffLib-LICENSE.txt").write_bytes(lic)
    fixtures = json.loads((SRC / "native-fixtures.json").read_text(encoding="utf-8"))
    (OUT / "native-fixtures.json").write_text(json.dumps({"fast": fixtures["fast"]}, indent=2), encoding="utf-8")
    attribution = [dict(preset="fast", name=cfg["name"], source=cfg["source"], source_sha256=cfg["source_sha256"])]
    (OUT / "attribution.json").write_text(json.dumps(attribution, indent=2), encoding="utf-8")
    (OUT / "NOTICE.txt").write_text(
        "EmoNexus 4.0 contains one official EmotiEffLib pretrained ONNX model (MobileFaceNet, mbf_va_mtl). Apache-2.0: see EmotiEffLib-LICENSE.txt.\n"
        + json.dumps(attribution, indent=2)
        + "\nUpstream commit: " + cfg["upstream_commit"] + ".\n"
        "Modifications (made in 3.1, unchanged in 3.2, 3.3 and 4.0): canonical seven-class Gather/Softmax, exclusion of contempt and valence/arousal, "
        "float16 weight storage and float32 computation. No fitting or training.\n"
        "Research: Savchenko et al., CVPRW 2024, Leveraging Pre-trained Multi-task Deep Models for Trustworthy Facial Analysis in Affective Behaviour Analysis In-the-Wild; EmotiEffLib.\n",
        encoding="utf-8")
    manifest = dict(version="4.0", single_model=True, preset="fast", name=cfg["name"], input_size=112,
                    file="models/mbf/emotion.onnx", sha256=SHA, bytes=(OUT / "models/mbf/emotion.onnx").stat().st_size,
                    identical_to="docs/model/v31/models/mbf/emotion.onnx (EmoNexus 3.1 fast)", source=cfg["source"],
                    source_sha256=SOURCE_SHA, license="Apache-2.0", training_performed=False, calibration_performed=False,
                    quantization_changed=False)
    (OUT / "model-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    onnx = sorted(p.relative_to(OUT).as_posix() for p in OUT.rglob("*.onnx"))
    assert onnx == ["models/mbf/emotion.onnx"], onnx
    print("V40_SINGLE_MODEL_PREPARED", json.dumps(manifest), flush=True)

if __name__ == "__main__":
    main()
