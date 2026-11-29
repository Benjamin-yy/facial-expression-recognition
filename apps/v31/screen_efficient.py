"""Screen an official MIT lightweight model on selection actors only; no training."""
from pathlib import Path
import sys,json,hashlib,urllib.request
import numpy as np,torch,gdown,onnx,onnxruntime as ort,cv2
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
UP="8d195375fb6afe98e6e1e27f06ec6cc71eedfd18"
BASE=f"https://raw.githubusercontent.com/zengqunzhao/EfficientFace/{UP}/"
cache=ROOT/"_efficient";(cache/"models").mkdir(parents=True,exist_ok=True)
(cache/"models/__init__.py").write_text("")
for name in ["EfficientFace.py","modulator.py"]:
    source=urllib.request.urlopen(BASE+"models/"+name,timeout=120).read().decode("utf-8")
    if name=="modulator.py":source=source.replace("in_tensor.size(2)","int(in_tensor.size(2))")
    (cache/"models"/name).write_text(source,encoding="utf-8")
sys.path.insert(0,str(cache))
from models.EfficientFace import efficient_face
class RecorderMeter:
    def __setstate__(self,state):self.__dict__.update(state)
path=cache/"rafdb.pth.tar"
gdown.download(id="1W_3JT2_c_2R18kPTUUfX5QvQM2km7APC",output=str(path),quiet=True)
print("EFFICIENT_RAW_SHA256",hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
safe=[RecorderMeter,np.core.multiarray._reconstruct,np.ndarray,np.dtype,np.dtypes.Float64DType,np.dtypes.Float32DType]
with torch.serialization.safe_globals(safe):
    ckpt=torch.load(path,map_location="cpu",weights_only=True)
state=ckpt.get("state_dict",ckpt);state={k.removeprefix("module."):v for k,v in state.items()}
original=efficient_face();original.load_state_dict(state,strict=True);original.eval();torch.set_num_threads(2)
class Seven(torch.nn.Module):
    def __init__(self):super().__init__();self.net=original
    def forward(self,x):return torch.softmax(self.net(x)[:,[6,5,4,1,2,3,0]],dim=1)
net=Seven().eval();out=ROOT/"candidates/efficient";out.mkdir(parents=True,exist_ok=True)
sample=torch.randn(1,3,224,224)
torch.onnx.export(net,sample,str(out/"emotion.onnx"),input_names=["input"],output_names=["probs"],opset_version=17,dynamo=False)
sys.path.insert(0,str(ROOT));from prepare_models import half_storage,CLASSES,ZH
m=half_storage(onnx.load(out/"emotion.onnx"));m.ir_version=8;onnx.save(m,out/"emotion.onnx")
sess=ort.InferenceSession(str(out/"emotion.onnx"),providers=["CPUExecutionProvider"])
for seed in range(4):
    x=np.random.default_rng(seed).normal(size=(1,3,224,224)).astype(np.float32)
    with torch.inference_mode():ref=net(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(sess.run(None,{"input":x})[0],ref,atol=.004,rtol=.03)
cfg=dict(version="3.1",name="EfficientFace RAF-DB (AAAI 2021)",classes=CLASSES,classes_zh=ZH,
    inputs=[dict(name="input",size=224)],output="probs",model_file="emotion.onnx",
    mean=[.57535914,.44928582,.40079932],std=[.20735591,.18981615,.18132027],crop_scale=1.15,align="none",
    apply_softmax=False,sha256=hashlib.sha256((out/"emotion.onnx").read_bytes()).hexdigest())
(out/"config.json").write_text(json.dumps(cfg),encoding="utf-8")
sys.path.insert(0,str(REPO/"apps/windows"))
from fer_core import EmotionModel,FaceDetector
from evaluate_color import metrics
from fetch_color import PROTOCOL
model=EmotionModel(str(out),prefer_gpu=False);detector=FaceDetector(str(REPO/"apps/windows/assets/face_detection_yunet_2023mar.onnx"))
manifest=json.loads((ROOT/"color_data/manifest.json").read_text());rows=[]
for entry in manifest["entries"]:
    if entry["actor"] not in PROTOCOL["selection_actors"]:continue
    frames=np.load(ROOT/"color_data"/(Path(entry["name"]).stem+".npz"))["frames"];p=[]
    for bgr in frames:
        box=detector.detect(bgr)
        if box:p.append(model.predict(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),box[0]))
    rows.append(dict(truth=entry["label"],predicted=int(np.mean(p,axis=0).argmax()) if p else -1))
result=metrics([x["truth"] for x in rows],[x["predicted"] for x in rows])
print("EFFICIENT_SELECTION_RESULT",json.dumps(result),flush=True)
(ROOT/"efficient-selection.json").write_text(json.dumps(dict(selection=result,holdout_tested=False,license="MIT",source=BASE,scope="Additional selection-only screen; architecture is from 2021, not a new model."),indent=2))
