"""Read-only cloud probe of published models and authorized dataset transport."""
import json,urllib.request,time,hashlib
from pathlib import Path
import onnx,onnxruntime as ort,numpy as np
UP="8de2d590c5d6174cd6c381848db64da54daff46f"
BASE=f"https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/{UP}/"
for name in ["mbf_va_mtl","mobilevit_va_mtl"]:
    p=Path(name+".onnx")
    p.write_bytes(urllib.request.urlopen(BASE+"models/affectnet_emotions/onnx/"+p.name,timeout=180).read())
    m=onnx.load(p);s=ort.InferenceSession(str(p),providers=["CPUExecutionProvider"])
    x=s.get_inputs()[0];shape=[int(v) if isinstance(v,int) else 1 for v in x.shape]
    y=s.run(None,{x.name:np.zeros(shape,np.float32)})
    print("MODEL_PROBE",name,json.dumps(dict(input=x.name,shape=shape,outputs=[dict(name=o.name,shape=o.shape) for o in s.get_outputs()],last_nodes=[dict(op=n.op_type,inputs=list(n.input),outputs=list(n.output)) for n in m.graph.node[-4:]],size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),sample=[z.tolist() for z in y])),flush=True)
for u in ["https://zenodo.org/records/1188976/files/Video_Speech_Actor_01.zip?download=1","https://zenodo.org/api/records/1188976"]:
    try:
        q=urllib.request.Request(u,headers={"Range":"bytes=0-9","User-Agent":"EmoNexus research validation/3.1"})
        with urllib.request.urlopen(q,timeout=120) as r:
            raw=r.read(2000 if "/api/" in u else 10)
            print("DATA_TRANSPORT",u,r.status,dict(r.headers),raw[:300].decode("utf-8","replace"),flush=True)
    except Exception as e:print("DATA_TRANSPORT_ERROR",str(e),flush=True)
