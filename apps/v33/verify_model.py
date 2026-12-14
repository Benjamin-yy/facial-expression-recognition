"""Verify the assembled 3.3 model: exactly one ONNX file, byte-identical to 3.1 fast, seven valid outputs matching 3.1 fixtures."""
import hashlib, json
from pathlib import Path
import numpy as np, onnxruntime as ort
MODEL = Path(__file__).resolve().parent / "model"
SHA = "32bb1c7293e407c8814adbdf3557eb88587afefd2f5128f0c433405fa8a3f07c"
V31 = Path(__file__).resolve().parents[2] / "docs/model/v31"

def main():
    onnx = sorted(p.relative_to(MODEL).as_posix() for p in MODEL.rglob("*.onnx"))
    assert onnx == ["models/mbf/emotion.onnx"], onnx
    raw = (MODEL / onnx[0]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    manifest = json.loads((MODEL / "model-manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "3.3" and manifest["single_model"] is True and manifest["sha256"] == SHA
    assert not manifest["training_performed"] and not manifest["calibration_performed"] and not manifest["quantization_changed"]
    assert raw == (V31 / "models/mbf/emotion.onnx").read_bytes(), "not byte-identical to 3.1 fast"
    assert (MODEL / "fast/config.json").read_bytes() == (V31 / "fast/config.json").read_bytes()
    assert sorted(p.name for p in MODEL.iterdir() if p.is_dir()) == ["fast", "models"]
    cfg = json.loads((MODEL / "fast/config.json").read_text(encoding="utf-8"))
    size = cfg["inputs"][0]["size"]; assert size == 112
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(MODEL / onnx[0]), so, providers=["CPUExecutionProvider"])
    mean = np.array(cfg["mean"], np.float32).reshape(1, 3, 1, 1); std = np.array(cfg["std"], np.float32).reshape(1, 3, 1, 1)
    fixtures = json.loads((MODEL / "native-fixtures.json").read_text())
    assert list(fixtures) == ["fast"]
    for f in fixtures["fast"]:
        px = np.array(f["rgb"], np.float32).reshape(1, 3, 1, 1) / 255
        x = np.broadcast_to((px - mean) / std, (1, 3, size, size)).copy()
        y = sess.run(["probs"], {"input": x})[0][0]
        assert y.shape == (7,) and np.isfinite(y).all() and abs(y.sum() - 1) < 1e-5
        np.testing.assert_allclose(y, f["probs"], atol=1e-5)
    print("V33_SINGLE_FAST_MODEL_VERIFIED", onnx[0], SHA, len(raw), "bytes", flush=True)

if __name__ == "__main__":
    main()
