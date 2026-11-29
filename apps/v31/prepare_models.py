"""Convert official Apache-2.0 EmotiEffLib ONNX checkpoints, with no fitting."""
import hashlib,json,urllib.request,time,copy
from pathlib import Path
import numpy as np,onnx,onnxruntime as ort
from onnx import helper,numpy_helper,TensorProto
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"candidates"
UP="8de2d590c5d6174cd6c381848db64da54daff46f"
BASE=f"https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/{UP}/"
CLASSES=["anger","disgust","fear","happiness","sadness","surprise","neutral"]
ZH=["生气","厌恶","恐惧","开心","悲伤","惊讶","平静"]
ORDER=[0,2,3,4,6,7,5]
SOURCES={
"mbf":("mbf_va_mtl",112,"0323ace52ea6dbe9aa4a909d20933f7b8629c3fb41249e338f4316abf2a4828c",.5,.5),
"mobilevit":("mobilevit_va_mtl",224,"93a2bee1f2e0b04e313c695078e9351c75e8fb4c457af4268a1716cb35601b0c",None,None)}
def fetch(path):return urllib.request.urlopen(BASE+path,timeout=180).read()
def half_storage(m):
    casts=[];initial=[]
    for t in m.graph.initializer:
        a=numpy_helper.to_array(t)
        if a.dtype==np.float32 and a.size>=256:
            name=t.name+"__fp16_storage"
            initial.append(numpy_helper.from_array(a.astype(np.float16),name))
            casts.append(helper.make_node("Cast",[name],[t.name],to=TensorProto.FLOAT))
        else:initial.append(t)
    del m.graph.initializer[:];m.graph.initializer.extend(initial)
    nodes=list(m.graph.node);del m.graph.node[:];m.graph.node.extend(casts+nodes)
    return m
def main():
    OUT.mkdir(exist_ok=True)
    license_raw=fetch("LICENSE")
    assert hashlib.sha1(f"blob {len(license_raw)}\0".encode()+license_raw).hexdigest()=="261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64"
    (OUT/"EmotiEffLib-LICENSE.txt").write_bytes(license_raw)
    reports={}
    for key,(name,size,digest,_,__) in SOURCES.items():
        raw=fetch("models/affectnet_emotions/onnx/"+name+".onnx")
        assert hashlib.sha256(raw).hexdigest()==digest
        model=onnx.load_from_string(raw)
        model.graph.initializer.append(numpy_helper.from_array(np.array(ORDER,np.int64),"emonexus_seven_indices"))
        native=model.graph.output[0].name
        model.graph.node.extend([helper.make_node("Gather",[native,"emonexus_seven_indices"],["emonexus_seven_logits"],axis=1),
                                 helper.make_node("Softmax",["emonexus_seven_logits"],["probs"],axis=1)])
        del model.graph.output[:]
        model.graph.output.append(helper.make_tensor_value_info("probs",TensorProto.FLOAT,[1,7]))
        model.graph.input[0].type.tensor_type.shape.dim[0].dim_value=1
        model.ir_version=8
        path=OUT/key;path.mkdir(exist_ok=True)
        so=ort.SessionOptions();so.intra_op_num_threads=2
        original=ort.InferenceSession(raw,so,providers=["CPUExecutionProvider"])
        full=ort.InferenceSession(model.SerializeToString(),so,providers=["CPUExecutionProvider"])
        onnx.save(half_storage(model),path/"emotion.onnx")
        onnx.checker.check_model(onnx.load(path/"emotion.onnx"))
        final=ort.InferenceSession(str(path/"emotion.onnx"),so,providers=["CPUExecutionProvider"])
        errors=[]
        for seed in range(8):
            x=np.random.default_rng(seed).uniform(-1,1,(1,3,size,size)).astype(np.float32)
            ref=original.run(None,{"input":x})[0][:,ORDER]
            ref=np.exp(ref-ref.max(1,keepdims=True));ref/=ref.sum(1,keepdims=True)
            a=full.run(["probs"],{"input":x})[0];b=final.run(["probs"],{"input":x})[0]
            np.testing.assert_allclose(a,ref,atol=1e-6,rtol=1e-5)
            np.testing.assert_allclose(b,ref,atol=4e-3,rtol=3e-2)
            errors.append(float(abs(b-ref).max()))
        cfg=dict(version="3.1",name="EmotiEffLib "+("MobileFaceNet" if key=="mbf" else "MobileViT"),
            inputs=[dict(name="input",size=size)],output="probs",classes=CLASSES,classes_zh=ZH,
            mean=[.5]*3 if key=="mbf" else [.485,.456,.406],std=[.5]*3 if key=="mbf" else [.229,.224,.225],
            crop_scale=1.15,align="none",apply_softmax=False,model_file="emotion.onnx",
            gate=dict(min_confidence=0.0,weak_neutral=0.0,ema_alpha=.45,vote_window=3,hysteresis_frames=2),
            tta_flip=False,adaptive_min_face=0,license="Apache-2.0",upstream_commit=UP,
            source=BASE+"models/affectnet_emotions/onnx/"+name+".onnx",source_sha256=digest,
            sha256=hashlib.sha256((path/"emotion.onnx").read_bytes()).hexdigest())
        (path/"config.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
        durations=[]
        for i in range(35):
            t=time.perf_counter();final.run(["probs"],{"input":x})
            if i>=5:durations.append((time.perf_counter()-t)*1000)
        reports[key]=dict(source_sha256=digest,converted_sha256=cfg["sha256"],bytes=(path/"emotion.onnx").stat().st_size,
            reference_max_abs_error=max(errors),cpu_median_ms=float(np.median(durations)),cpu_p95_ms=float(np.percentile(durations,95)),
            scope="GitHub Actions x86 CPU; not Android hardware",license="Apache-2.0")
        print("CANDIDATE_VALIDATION",key,json.dumps(reports[key]),flush=True)
    (OUT/"conversion.json").write_text(json.dumps(reports,indent=2),encoding="utf-8")
if __name__=="__main__":main()
