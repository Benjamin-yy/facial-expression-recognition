"""Download official LibreFace 2.0 (FG 2026) RepVGG weights. No fitting or training."""
import hashlib, importlib.util, json, sys, time, urllib.request
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "model"
UP = "b98b2598f2ef14979f17a71b8fd280326d4d9748"
BLOB = "e7f1e419e3ea4a977dddaedef639349749394a6b"
BASE = f"https://raw.githubusercontent.com/ihp-lab/LibreFace/{UP}/"
WEIGHT_PATH = "Facial_Expression_Recognition/new_checkpoints_fm_repvgg/AffectNet/repvgg.pt"
CLASSES = ["anger","disgust","fear","happiness","sadness","surprise","neutral"]
ZH = ["生气","厌恶","恐惧","开心","悲伤","惊讶","平静"]
ORDER = [6,5,4,1,2,3,0]

def fetch(path):
    return urllib.request.urlopen(BASE + path, timeout=180).read()

def half_storage(m):
    casts, keep = [], []
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 256:
            h = numpy_helper.from_array(arr.astype(np.float16), init.name+"__half")
            keep.append(h)
            casts.append(helper.make_node("Cast",[h.name],[init.name],to=TensorProto.FLOAT))
        else:
            keep.append(init)
    del m.graph.initializer[:]; m.graph.initializer.extend(keep)
    nodes = list(m.graph.node); del m.graph.node[:]; m.graph.node.extend(casts+nodes)
    return m

def main():
    torch.set_num_threads(2); torch.manual_seed(7)
    cache = ROOT / "_upstream"; cache.mkdir(exist_ok=True)
    raw = fetch(WEIGHT_PATH)
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==BLOB
    (cache/"repvgg.pt").write_bytes(raw)
    source = fetch("libreface/Facial_Expression_Recognition/models/repvgg.py").decode()
    # Only skip ImageNet initialisation; ALL parameters below are replaced by the official checkpoint.
    source = source.replace('pretrained=True','pretrained=False')
    (cache/"repvgg_source.py").write_text(source,encoding="utf-8")
    spec = importlib.util.spec_from_file_location("upstream_repvgg",cache/"repvgg_source.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    original = mod.RepVGG(SimpleNamespace(fm_distillation=True,dropout=.1,num_labels=8))
    state = torch.load(cache/"repvgg.pt",map_location="cpu",weights_only=True)["model"]
    original.load_state_dict(state,strict=True); original.eval()
    import copy
    unfused=copy.deepcopy(original)
    # Official timm deployment conversion folds convolution/batchnorm branches; no optimisation by fitting.
    from timm.utils import reparameterize_model
    original=reparameterize_model(original,inplace=False).eval()
    class Seven(torch.nn.Module):
        def __init__(self, net):
            super().__init__(); self.net=net
            self.register_buffer("order",torch.tensor(ORDER,dtype=torch.long))
        def forward(self,x):
            scores=self.net(x)[0].index_select(1,self.order)
            return scores/scores.sum(dim=1,keepdim=True).clamp_min(1e-12)
    net=Seven(original).eval(); ref=Seven(unfused).eval()
    sample=torch.randn(1,3,224,224)
    with torch.inference_mode():
        np.testing.assert_allclose(net(sample).numpy(),ref(sample).numpy(),atol=1e-5,rtol=1e-4)
    folder=OUT/"shared"; folder.mkdir(parents=True,exist_ok=True)
    path=folder/"emotion.onnx"
    torch.onnx.export(net,sample,str(path),input_names=["input_224"],output_names=["probs"],opset_version=17,
                      dynamic_axes=None,dynamo=False)
    model=half_storage(onnx.load(path)); model.ir_version=8
    onnx.checker.check_model(model); onnx.save(model,path)
    cfg=dict(version="3.0",name="LibreFace 2.0 · FG 2026",inputs=[dict(name="input_224",size=224)],
             output="probs",classes=CLASSES,classes_zh=ZH,mean=[.485,.456,.406],std=[.229,.224,.225],
             crop_scale=1.25,align="rotate",apply_softmax=False,model_file="../shared/emotion.onnx",
             gate=dict(min_confidence=0.0,weak_neutral=0.0,ema_alpha=.45,vote_window=3,hysteresis_frames=2),
             sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             source=BASE+WEIGHT_PATH,source_git_blob=BLOB,source_sha256=hashlib.sha256(raw).hexdigest(),
             score_definition="Official sigmoid scores restricted to seven classes and sum-normalised; not calibrated confidence",
             license="USC educational, research and non-profit")
    for preset,tta in [("fast",False),("balanced",True)]:
        dest=OUT/preset;dest.mkdir(exist_ok=True)
        (dest/"config.json").write_text(json.dumps(dict(cfg,preset=preset,tta_flip=tta),ensure_ascii=False,indent=2),encoding="utf-8")
    license_text=fetch("LICENSE.rst")
    (OUT/"LibreFace-LICENSE.txt").write_bytes(license_text)
    so=ort.SessionOptions();so.intra_op_num_threads=2
    sess=ort.InferenceSession(str(path),so,providers=["CPUExecutionProvider"])
    errors=[]
    for seed in range(8):
        x=np.random.default_rng(seed).normal(size=(1,3,224,224)).astype(np.float32)
        y=sess.run(None,{"input_224":x})[0]
        with torch.inference_mode(): expected=ref(torch.from_numpy(x)).numpy()
        errors.append(float(abs(y-expected).max()))
        assert y.shape==(1,7) and np.isfinite(y).all() and (y>=0).all()
        np.testing.assert_allclose(y.sum(axis=1),[1],atol=1e-5)
        np.testing.assert_allclose(y,expected,atol=2e-3,rtol=2e-2)
    durations=[]
    for i in range(30):
        t=time.perf_counter();sess.run(None,{"input_224":x})
        if i>=5:durations.append((time.perf_counter()-t)*1000)
    report=dict(model="LibreFace 2.0 RepVGG-A0",paper_year=2026,upstream_commit=UP,
                classes=CLASSES,parameters=sum(p.numel() for p in net.parameters()),
                size_mb=round(path.stat().st_size/1e6,2),reference_max_abs_error=max(errors),
                cpu_2threads_median_ms=float(np.median(durations)),cpu_2threads_p95_ms=float(np.percentile(durations,95)),
                benchmark_scope="GitHub Actions x86 CPU; not a phone measurement",accuracy="Not measured on a held-out labelled dataset",
                training_performed=False,source_git_blob=BLOB,sha256=cfg["sha256"])
    (OUT/"validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
