"""Fetch pinned author weights, validate hashes, export exact seven-class ONNX heads.

No training. v2.0 docs/model and models/best_model.pt are never modified.
"""
import hashlib
import importlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent
UPSTREAM = "8de2d590c5d6174cd6c381848db64da54daff46f"
CLASSES = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]
ZH = ["生气", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静"]
SPECS = {
    "fast": ("mbf_va_mtl", "194db927ec135679e5cd0a267c5605e2e9d68e7e", 112, [0.5]*3, [0.5]*3),
}

DDAM_COMMIT = "cebfe5c5969b7d1fd64ecd775e318d3834ca76bb"

def verified_download(url, blob):
    raw = urllib.request.urlopen(url, timeout=120).read()
    actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if actual != blob: raise ValueError("Unexpected upstream blob: " + actual)
    return raw

def prepare_ddam():
    import torch
    from torch import nn
    base = f"https://raw.githubusercontent.com/SainingZhang/DDAMFN/{DDAM_COMMIT}/DDAMFN%2B%2B"
    vendor = ROOT / "_upstream_ddam"
    (vendor / "networks").mkdir(parents=True, exist_ok=True)
    (vendor / "networks" / "__init__.py").write_text("", encoding="utf-8")
    for name, blob in [("DDAM.py", "4651d31eab2047b525ed045f6a69b128034d15eb"), ("MixedFeatureNet.py", "1c66bf87a4b25642e840aadecefb301d4aef0823")]:
        (vendor / "networks" / name).write_bytes(verified_download(base+"/networks/"+name, blob))
    sys.path.insert(0, str(vendor))
    from networks.DDAM import DDAMNet
    folder = ROOT / "model" / "balanced"; folder.mkdir(parents=True, exist_ok=True)
    url = base+"/checkpoints_ver2.0/affecnet7_epoch19_acc0.671.pth"
    blob = "a2399a1346f184f12725b37b3969bcc41529cdec"
    raw = verified_download(url, blob)
    import io
    checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    net = DDAMNet(num_class=7, num_head=2, pretrained=False).eval()
    net.load_state_dict(checkpoint["model_state_dict"], strict=True)
    class Seven(nn.Module):
        def __init__(self):
            super().__init__(); self.net = net
            self.register_buffer("order", torch.tensor([6, 5, 4, 1, 2, 3, 0]))
        def forward(self, x): return self.net(x)[0].index_select(1, self.order).softmax(1)
    model = Seven().eval(); torch.set_num_threads(2)
    x = torch.randn(1,3,112,112)
    path = folder / "emotion.onnx"
    with torch.no_grad():
        torch.onnx.export(model, x, str(path), input_names=["input"], output_names=["probs"], opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(path))
    cfg = dict(name="DDAMFN++ AffectNet-7", preset="balanced", inputs=[dict(name="input", size=112)], output="probs",
               classes=CLASSES, classes_zh=ZH, mean=[.485,.456,.406], std=[.229,.224,.225], crop_scale=1.0,
               apply_softmax=False, align=True, model_file="emotion.onnx", version="2.1", source=url,
               upstream_commit=DDAM_COMMIT, upstream_blob_sha=blob, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               mapping_note="Native seven-class author checkpoint. Reorder logits [6,5,4,1,2,3,0], then softmax. No training.",
               author_reported_affectnet7_accuracy=.671, benchmark_note="Author checkpoint metric, not this app or v2.0 test metric.")
    (folder / "config.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
    opts = ort.SessionOptions(); opts.intra_op_num_threads=2
    sess = ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
    for _ in range(3):
        x=torch.randn(1,3,112,112)
        with torch.no_grad(): ref=model(x).numpy()
        p=sess.run(None,{"input":x.numpy()})[0]
        np.testing.assert_allclose(p,ref,rtol=3e-4,atol=3e-5)
        assert p.shape==(1,7) and np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(),1,atol=1e-5)
    times=[]
    for _ in range(12):
        start=time.perf_counter();sess.run(None,{"input":x.numpy()});times.append((time.perf_counter()-start)*1000)
    return dict(preset="balanced",name=cfg["name"],size_bytes=path.stat().st_size,input=112,
                cpu_median_ms=float(np.median(times[2:])),equivalence="PASS",sha256=cfg["sha256"])

def prepare(key, spec):
    name, blob, size, mean, std = spec
    folder = ROOT / "model" / key
    folder.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/{UPSTREAM}/models/affectnet_emotions/onnx/{name}.onnx"
    raw = urllib.request.urlopen(url, timeout=120).read()
    actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if actual != blob:
        raise ValueError(f"Upstream weight hash mismatch: {actual}")
    model = onnx.load_model_from_string(raw)
    original = model.graph.output[0].name
    # Upstream order: anger, contempt, disgust, fear, happiness, neutral, sadness, surprise, V, A.
    model.graph.initializer.append(numpy_helper.from_array(np.array([0, 2, 3, 4, 6, 7, 5], dtype=np.int64), "v21_indices"))
    model.graph.node.extend([
        helper.make_node("Gather", [original, "v21_indices"], ["v21_logits"], axis=1),
        helper.make_node("Softmax", ["v21_logits"], ["probs"], axis=1),
    ])
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, 7]))
    onnx.checker.check_model(model)
    path = folder / "emotion.onnx"
    onnx.save(model, path)
    inp = model.graph.input[0].name
    cfg = dict(name=name, preset=key, inputs=[dict(name=inp, size=size)], output="probs",
               classes=CLASSES, classes_zh=ZH, mean=mean, std=std, crop_scale=1.0,
               apply_softmax=False, align=True, model_file="emotion.onnx", version="2.1",
               source=url, upstream_commit=UPSTREAM, upstream_blob_sha=blob,
               sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               mapping_note="Select seven logits, omit contempt and VA, then softmax. No retraining.")
    (folder / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    original_sess = ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(21)
    for _ in range(3):
        x = rng.normal(size=(1, 3, size, size)).astype(np.float32)
        y = sess.run(None, {inp:x})[0]
        scores = original_sess.run(None, {inp:x})[0][:, [0, 2, 3, 4, 6, 7, 5]]
        ref = np.exp(scores - scores.max(axis=1, keepdims=True)); ref /= ref.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(y, ref, atol=2e-5, rtol=2e-5)
        assert y.shape == (1, 7) and np.isfinite(y).all() and np.all(y >= 0)
        np.testing.assert_allclose(y.sum(), 1, atol=1e-5)
    times = []
    for _ in range(12):
        start = time.perf_counter(); sess.run(None, {inp:x}); times.append((time.perf_counter()-start)*1000)
    return dict(preset=key, name=name, size_bytes=path.stat().st_size, input=size,
                cpu_median_ms=float(np.median(times[2:])), equivalence="PASS", sha256=cfg["sha256"])

if __name__ == "__main__":
    results = [prepare_ddam()] + [prepare(k, v) for k,v in SPECS.items()]
    (ROOT / "model" / "validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for filename in ("LICENSE",):
        url = f"https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/{UPSTREAM}/{filename}"
        (ROOT / "model" / "EmotiEffLib-LICENSE.txt").write_bytes(urllib.request.urlopen(url, timeout=60).read())
    print(json.dumps(results, indent=2))
