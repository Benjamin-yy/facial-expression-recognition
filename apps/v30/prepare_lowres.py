"""Additional low-resolution profile from a separately published seven-class checkpoint. No training."""
from pathlib import Path
import json,hashlib,urllib.request,time
import torch,timm,numpy as np,onnx,onnxruntime as ort
from torch.nn import functional as F
from prepare_models import half_storage,CLASSES,ZH
ROOT=Path(__file__).resolve().parent
UP="dffd2628d872377b245f957202c06bbb7cb7e42d"
BASE=f"https://raw.githubusercontent.com/TyomPapiyan/fer2013-emotion-scanner/{UP}/"
def main():
    torch.set_num_threads(2)
    raw=urllib.request.urlopen(BASE+"fer2013_emotion_resnet18_v2.pt",timeout=180).read()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()=="e54aee35d3fb181d33f2f7dd9a67b0425bb70ee1"
    path=ROOT/"_lowres.pt";path.write_bytes(raw)
    ckpt=torch.load(path,map_location="cpu",weights_only=True)
    print("LOWRES_METADATA",json.dumps({k:v for k,v in ckpt.items() if k!="state_dict"},default=str)[:6000],flush=True)
    model=timm.create_model(ckpt["model_name"],pretrained=False,num_classes=ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"],strict=True);model.eval()
    aliases={"anger":"angry","happiness":"happy","sadness":"sad"}
    order=[ckpt["classes"].index(aliases.get(c,c)) for c in CLASSES]
    size=int(ckpt["src_size"]);input_name="input_"+str(size)
    class Export(torch.nn.Module):
        def __init__(self):
            super().__init__();self.model=model
            self.register_buffer("mean",torch.tensor(ckpt["mean"]).reshape(1,3,1,1));self.register_buffer("std",torch.tensor(ckpt["std"]).reshape(1,3,1,1))
            self.register_buffer("gray",torch.tensor([.299,.587,.114]).reshape(1,3,1,1))
            self.register_buffer("order",torch.tensor(order))
        def forward(self,x):
            x=(x*self.gray).sum(dim=1,keepdim=True)
            x=F.interpolate(x,size=(int(ckpt["img_size"]),)*2,mode="bilinear",align_corners=False)
            x=(x.expand(-1,3,-1,-1)-self.mean)/self.std
            p=torch.softmax(self.model(x),dim=1)
            q=torch.softmax(self.model(torch.flip(x,dims=[3])),dim=1)
            return ((p+q)*.5).index_select(1,self.order)
    net=Export().eval();x=torch.randn(1,3,size,size)
    folder=ROOT/"model/lowres";folder.mkdir(parents=True,exist_ok=True);target=folder/"emotion.onnx"
    torch.onnx.export(net,x,target,input_names=[input_name],output_names=["probs"],opset_version=17,dynamo=False)
    m=half_storage(onnx.load(target));m.ir_version=8;onnx.checker.check_model(m);onnx.save(m,target)
    cfg=dict(name="SWSL-ResNet18 · Low Resolution",inputs=[dict(name=input_name,size=size)],output="probs",
        classes=CLASSES,classes_zh=ZH,mean=[0]*3,std=[1]*3,crop_scale=1.15,align="none",apply_softmax=False,model_file="emotion.onnx",
        source=BASE+"fer2013_emotion_resnet18_v2.pt",source_sha256=hashlib.sha256(raw).hexdigest(),upstream_commit=UP,
        training_performed=False,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        gate=dict(min_confidence=0,weak_neutral=0,ema_alpha=.45,vote_window=3,hysteresis_frames=2))
    (folder/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    so=ort.SessionOptions();so.intra_op_num_threads=2
    sess=ort.InferenceSession(str(target),so,providers=["CPUExecutionProvider"]);errors=[]
    for seed in range(5):
        a=np.random.default_rng(seed).uniform(size=(1,3,size,size)).astype(np.float32)
        p=sess.run(None,{input_name:a})[0]
        with torch.no_grad():q=net(torch.from_numpy(a)).numpy()
        errors.append(float(abs(p-q).max()));np.testing.assert_allclose(p,q,atol=.003,rtol=.03)
    ts=[]
    for i in range(20):
        t=time.perf_counter();sess.run(None,{input_name:a})
        if i>3:ts.append((time.perf_counter()-t)*1000)
    print("LOWRES_VALIDATION",json.dumps(dict(size_mb=target.stat().st_size/1e6,cpu_ms=float(np.median(ts)),max_error=max(errors))),flush=True)
    (ROOT/"model/LowRes-LICENSE.txt").write_bytes(urllib.request.urlopen(BASE+"LICENSE").read())
if __name__=="__main__":main()
