"""EmoNexus v2.2 model builder. No training: composes two existing networks into one ONNX graph.

balanced ("精度"): v2.0 EfficientNet-B0 (HSEmotion enet_b0_8_va_mtl fine-tuned in v2.0, flip TTA inside graph,
          docs/model/emotion.onnx, 7 emotions) + EmotiEffLib MobileFaceNet mbf_va_mtl (8 classes incl. neutral,
          pinned upstream commit). Emotions = 0.7*B0 + 0.3*MBF(7 emotions renormalised); neutral = MBF neutral prob;
          output = [emotions*(1-neutral), neutral].
fast ("极速"): MobileFaceNet alone, 8 classes reordered.
Output order (both): anger contempt disgust fear happiness sadness surprise neutral.
Both inputs take ImageNet-normalised RGB crops; the MobileFaceNet [-1,1] normalisation is converted inside the graph,
so every app uses one preprocessing path. Weights are stored as fp16 (compute fp32). No int8 quantisation.
"""
import hashlib, json, os, sys, urllib.request
from pathlib import Path
import numpy as np, onnx
from onnx import helper, numpy_helper, TensorProto, version_converter, compose

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
OUT = REPO / "docs" / "model" / "v22"
UP = "8de2d590c5d6174cd6c381848db64da54daff46f"
MBF_URL = f"https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/{UP}/models/affectnet_emotions/onnx/mbf_va_mtl.onnx"
MBF_BLOB = "194db927ec135679e5cd0a267c5605e2e9d68e7e"
CLASSES = ["anger", "contempt", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]
ZH = ["生气", "轻蔑", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
W_B0 = 0.7

def fetch_mbf():
    cache = Path(os.environ.get("MBF_ONNX", ROOT / "_mbf_va_mtl.onnx"))
    raw = cache.read_bytes() if cache.exists() else urllib.request.urlopen(MBF_URL, timeout=120).read()
    sha = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if sha != MBF_BLOB: raise SystemExit("MobileFaceNet upstream blob mismatch: " + sha)
    return onnx.load_model_from_string(raw)

def const(name, arr): return numpy_helper.from_array(np.asarray(arr), name)

def fp16_storage(m):
    g = m.graph; casts, keep = [], []
    for init in g.initializer:
        a = numpy_helper.to_array(init)
        if a.dtype == np.float32 and a.size >= 256:
            h = numpy_helper.from_array(a.astype(np.float16), init.name + "__fp16"); keep.append(h)
            casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT, name="cast_" + init.name))
        else: keep.append(init)
    del g.initializer[:]; g.initializer.extend(keep)
    nodes = list(g.node); del g.node[:]; g.node.extend(casts + nodes)
    return m

def mbf_head(prefix_in, mbf_out, g_nodes, g_inits, tag):
    """ImageNet-normalised input -> mbf [-1,1] input nodes are added by caller; this builds q8 -> (emotions7, neutral)."""
    g_inits += [const(f"{tag}_s", np.array([0], np.int64)), const(f"{tag}_e", np.array([8], np.int64)), const(f"{tag}_ax", np.array([1], np.int64)),
                const(f"{tag}_emo_idx", np.array([0, 1, 2, 3, 4, 6, 7], np.int64)), const(f"{tag}_neu_idx", np.array([5], np.int64))]
    g_nodes += [helper.make_node("Slice", [mbf_out, f"{tag}_s", f"{tag}_e", f"{tag}_ax"], [f"{tag}_l8"]),
                helper.make_node("Softmax", [f"{tag}_l8"], [f"{tag}_q8"], axis=1),
                helper.make_node("Gather", [f"{tag}_q8", f"{tag}_emo_idx"], [f"{tag}_qe"], axis=1),
                helper.make_node("Gather", [f"{tag}_q8", f"{tag}_neu_idx"], [f"{tag}_qn"], axis=1)]
    return f"{tag}_qe", f"{tag}_qn"

def norm_nodes(inp, out, nodes, inits, tag):
    # x_mbf = (x*std + mean - 0.5) / 0.5
    inits += [const(f"{tag}_a", (STD * 2).reshape(1, 3, 1, 1)), const(f"{tag}_b", ((MEAN - .5) * 2).reshape(1, 3, 1, 1))]
    nodes += [helper.make_node("Mul", [inp, f"{tag}_a"], [f"{tag}_xa"]), helper.make_node("Add", [f"{tag}_xa", f"{tag}_b"], [out])]

def prepare_mbf():
    m = version_converter.convert_version(fetch_mbf(), 17); m.ir_version = 8
    m = compose.add_prefix(m, "mbf/")
    return m

def build_fast():
    m = prepare_mbf(); g = m.graph; nodes, inits = [], []
    old_in = g.input[0].name; out0 = g.output[0].name
    for n in g.node:
        for i, x in enumerate(n.input):
            if x == old_in: n.input[i] = "mbf_x"
    norm_nodes("input_112", "mbf_x", nodes, inits, "fn")
    qe, qn = mbf_head(None, out0, nodes, inits, "fh")
    nodes.append(helper.make_node("Concat", [qe, qn], ["probs"], axis=1))
    g.node.extend(nodes); g.initializer.extend(inits)
    del g.input[:]; g.input.append(helper.make_tensor_value_info("input_112", TensorProto.FLOAT, ["batch", 3, 112, 112]))
    del g.output[:]; g.output.append(helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["batch", 8]))
    # nodes must be topologically sorted: norm first
    all_nodes = list(g.node); del g.node[:]; g.node.extend(nodes[:2] + [n for n in all_nodes if n not in nodes] + nodes[2:])
    return m

def build_balanced():
    b0 = onnx.load(REPO / "docs/model/emotion.onnx")   # v2.0 model, fp16 storage, flip TTA in graph
    b0 = compose.add_prefix(b0, "b0/")
    mb = prepare_mbf()
    m = compose.merge_models(b0, mb, io_map=[])
    g = m.graph; nodes, inits = [], []
    b0_in, mbf_in = "b0/input_224", mb.graph.input[0].name
    b0_out, mbf_out = "b0/probs", mb.graph.output[0].name
    for n in g.node:
        for i, x in enumerate(n.input):
            if x == b0_in: n.input[i] = "input_224"
            if x == mbf_in: n.input[i] = "mbf_x"
    pre = []; norm_nodes("input_112", "mbf_x", pre, inits, "bn")
    qe, qn = mbf_head(None, mbf_out, nodes, inits, "bh")
    inits += [const("b0_idx", np.array([2, 6, 5, 3, 0, 1, 4], np.int64)), const("w_b0", np.float32(W_B0)), const("w_mbf", np.float32(1 - W_B0)),
              const("one", np.float32(1.0)), const("rs_ax", np.array([1], np.int64))]
    nodes += [helper.make_node("Gather", [b0_out, "b0_idx"], ["be"], axis=1),
              helper.make_node("ReduceSum", [qe, "rs_ax"], ["qe_sum"], keepdims=1),
              helper.make_node("Div", [qe, "qe_sum"], ["qe_n"]),
              helper.make_node("Mul", ["be", "w_b0"], ["be_w"]), helper.make_node("Mul", ["qe_n", "w_mbf"], ["qe_w"]),
              helper.make_node("Add", ["be_w", "qe_w"], ["emo"]),
              helper.make_node("Sub", ["one", qn], ["not_neu"]),
              helper.make_node("Mul", ["emo", "not_neu"], ["emo_s"]),
              helper.make_node("Concat", ["emo_s", qn], ["probs"], axis=1)]
    all_nodes = list(g.node); del g.node[:]; g.node.extend(pre + all_nodes + nodes); g.initializer.extend(inits)
    del g.input[:]
    g.input.extend([helper.make_tensor_value_info("input_224", TensorProto.FLOAT, ["batch", 3, 224, 224]),
                    helper.make_tensor_value_info("input_112", TensorProto.FLOAT, ["batch", 3, 112, 112])])
    del g.output[:]; g.output.append(helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["batch", 8]))
    return m

def main():
    import onnxruntime as ort
    report = {}
    for key, fn, inputs, name in [("balanced", build_balanced, [("input_224", 224), ("input_112", 112)], "B0(v2.0)+MobileFaceNet 融合"),
                                  ("fast", build_fast, [("input_112", 112)], "MobileFaceNet (EmotiEffLib)")]:
        m = fn(); m = fp16_storage(m); onnx.checker.check_model(m)
        folder = OUT / key; folder.mkdir(parents=True, exist_ok=True)
        path = folder / "emotion.onnx"; onnx.save(m, path)
        cfg = dict(name=name, preset=key, version="2.2", inputs=[dict(name=n, size=s) for n, s in inputs], output="probs",
                   classes=CLASSES, classes_zh=ZH, neutral_class="neutral", mean=MEAN.tolist(), std=STD.tolist(),
                   crop_scale=1.25, align="rotate", apply_softmax=False, model_file="emotion.onnx",
                   gate=dict(min_confidence=0.45, weak_neutral=0.25, ema_alpha=0.3, vote_window=5, hysteresis_frames=3),
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   sources=dict(b0="v2.0 EmoNexus model (HSEmotion enet_b0_8_va_mtl fine-tuned), docs/model/emotion.onnx" if key == "balanced" else None,
                                mbf=MBF_URL, mbf_license="EmotiEffLib Apache-2.0"))
        (folder / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0); feeds = {n: rng.normal(size=(1, 3, sz, sz)).astype(np.float32) for n, sz in inputs}
        p = s.run(None, feeds)[0]; assert p.shape == (1, 8) and np.isfinite(p).all() and abs(p.sum() - 1) < 1e-4, p
        import time; ts = []
        for _ in range(15):
            t = time.perf_counter(); s.run(None, feeds); ts.append((time.perf_counter() - t) * 1000)
        report[key] = dict(size_mb=round(path.stat().st_size / 1e6, 2), cpu_ms_median=round(float(np.median(ts[3:])), 1), sha256=cfg["sha256"])
    (OUT / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8"); print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
