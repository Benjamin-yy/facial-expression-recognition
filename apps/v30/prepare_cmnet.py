"""Validate the official TIP 2026 CMNet checkpoints with strict inference-parameter loading."""
from pathlib import Path
import sys,re,json,hashlib,time,urllib.request
import numpy as np,torch,onnx,onnxruntime as ort,gdown
from prepare_models import half_storage,CLASSES,ZH
ROOT=Path(__file__).resolve().parent
UP="d70eada1f67122364639024cdadffe6b395ecb4e"
BASE=f"https://raw.githubusercontent.com/hellloxiaotian/CMNet/{UP}/"
CHECKPOINTS={
"affectnet7":("1iVW4RuRmXqXeoN0WjCU_Npg_Mgykw8kV","a3b12edd108c593b5dff85c1138193bba32e7ac382a62261430b697bd6c3227b"),
"rafdb":("1uCSMIa1lAlGUktxof9BAbPGarH_DX8rG","b9522830fd63affe90f0d23e31b611ed30df39a6a329a0f7a186120942ea8f77")}
class RecorderMeter:
    def __setstate__(self,state):self.__dict__.update(state)
def main():
    torch.set_num_threads(2);torch.manual_seed(5)
    cache=ROOT/"_cm";(cache/"network").mkdir(parents=True,exist_ok=True)
    (cache/"network/__init__.py").write_text("")
    for file in ["my_model.py","mya.py","attention.py"]:
        source=urllib.request.urlopen(BASE+"network/"+file,timeout=120).read().decode("utf-8-sig")
        if file=="my_model.py":
            source=re.sub(r"        checkpoint=torch.load[^\n]*\n        self.resnet.load_state_dict[^\n]*\n","",source)
            source=re.sub(r"        print\(f'x5:[^\n]*\n","",source)
        (cache/"network"/file).write_text(source,encoding="utf-8")
    sys.path.insert(0,str(cache))
    from network.my_model import Model_5
    safe=[(RecorderMeter,"__main__.RecorderMeter"),np.ndarray,np.dtype,np.core.multiarray._reconstruct,
          np.dtypes.Float32DType,np.dtypes.Float64DType,np.dtypes.Int32DType,np.dtypes.Int64DType]
    report={}
    for key,(file_id,sha) in CHECKPOINTS.items():
        import os
        if os.environ.get("CMNET_RELEASE")=="1" and key!="affectnet7":continue
        path=cache/(key+".pth");gdown.download(id=file_id,output=str(path),quiet=False)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        with torch.serialization.safe_globals(safe):
            checkpoint=torch.load(path,map_location="cpu",weights_only=True)
        state={k.removeprefix("module."):v for k,v in checkpoint["state_dict"].items()}
        model=Model_5(num_class=7).eval()
        required=set(model.state_dict());extras=set(state)-required
        # Older upstream checkpoints may retain an unused second backbone. No inference parameter is omitted.
        assert all(k.startswith("resnet2.") for k in extras),sorted(extras)
        model.load_state_dict({k:v for k,v in state.items() if k in required},strict=True)
        class Seven(torch.nn.Module):
            def __init__(self):
                super().__init__();self.model=model;self.register_buffer("order",torch.tensor([6,5,4,1,2,3,0]))
            def forward(self,x):return torch.softmax(self.model(x)[0].index_select(1,self.order),dim=1)
        net=Seven().eval();x=torch.randn(1,3,224,224)
        folder=ROOT/"model"/("cmnet-"+key);folder.mkdir(parents=True,exist_ok=True);target=folder/"emotion.onnx"
        torch.onnx.export(net,x,target,input_names=["input_224"],output_names=["probs"],opset_version=17,dynamo=False)
        graph=half_storage(onnx.load(target));graph.ir_version=8;onnx.checker.check_model(graph);onnx.save(graph,target)
        cfg=dict(name="CMNet · TIP 2026 · "+key,version="3.0",inputs=[dict(name="input_224",size=224)],output="probs",
                 classes=CLASSES,classes_zh=ZH,mean=[.485,.456,.406],std=[.229,.224,.225],crop_scale=1.0,align="rotate",
                 apply_softmax=False,model_file="emotion.onnx",upstream_commit=UP,source_sha256=sha,source="https://drive.google.com/uc?id="+file_id,
                 sha256=hashlib.sha256(target.read_bytes()).hexdigest(),training_performed=False,
                 gate=dict(min_confidence=0,weak_neutral=0,ema_alpha=.45,vote_window=3,hysteresis_frames=2))
        (folder/"config.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
        so=ort.SessionOptions();so.intra_op_num_threads=2
        sess=ort.InferenceSession(str(target),so,providers=["CPUExecutionProvider"]);errors=[]
        for seed in range(5):
            a=np.random.default_rng(seed).normal(size=(1,3,224,224)).astype(np.float32)
            p=sess.run(None,{"input_224":a})[0]
            with torch.no_grad():q=net(torch.from_numpy(a)).numpy()
            errors.append(float(abs(p-q).max()));np.testing.assert_allclose(p,q,atol=.003,rtol=.03)
            assert p.shape==(1,7) and np.isfinite(p).all() and abs(p.sum()-1)<1e-5
        times=[]
        for i in range(20):
            t=time.perf_counter();sess.run(None,{"input_224":a})
            if i>3:times.append((time.perf_counter()-t)*1000)
        report[key]=dict(size_mb=target.stat().st_size/1e6,cpu_median_ms=float(np.median(times)),max_error=max(errors),source_sha256=sha)
        print("CMNET_VALIDATED",key,json.dumps(report[key]),flush=True)
    (ROOT/"model/cmnet-validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
if __name__=="__main__":main()
