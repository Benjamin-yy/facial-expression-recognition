"""Export SWP-Lite++ (ICCE-Taiwan 2026) official RAF-DB checkpoint, without training."""
import hashlib, importlib.util, json, time, urllib.request
from pathlib import Path
import gdown, torch, onnx, numpy as np, onnxruntime as ort
from prepare_models import half_storage, CLASSES, ZH

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'model'
UPSTREAM='c53ee27b8dcb7d8af63395d072fc04be1e467e09'
URL=f'https://raw.githubusercontent.com/byc77/SWP-Lite-FER/{UPSTREAM}/networks/SWP_cbpbn.py'
FILE_ID='1-Vi-g0LGt_DJ03E4Ls5AOVFr8q6dRUUK'
SHA='6eec1df81318aaa09998e377146c520b628444f1bf76bf24aec26b6ec427e0f9'
ORDER=[5,2,1,3,4,0,6] # official RAF-DB label IDs: surprise,fear,disgust,happiness,sadness,anger,neutral

def main():
    torch.set_num_threads(2);torch.manual_seed(3)
    cache=ROOT/'_swp';cache.mkdir(exist_ok=True)
    weight=cache/'official.pth'
    gdown.download(id=FILE_ID,output=str(weight),quiet=False)
    raw=weight.read_bytes();assert hashlib.sha256(raw).hexdigest()==SHA
    code=urllib.request.urlopen(URL,timeout=120).read().decode('utf-8-sig')
    (cache/'network.py').write_text(code,encoding='utf-8')
    spec=importlib.util.spec_from_file_location('official_swp',cache/'network.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    ckpt=torch.load(weight,map_location='cpu',weights_only=True)
    print('OFFICIAL_ARGUMENTS',ckpt.get('args'),flush=True)
    state={k.replace('module.','').replace('_orig_mod.',''):v for k,v in ckpt['model'].items()}
    net=module.SWPNet(num_classes=7,pretrained=False,feat_dim=state['classifier.weight'].shape[1],use_eca=any('eca_s3.conv' in k for k in state),use_gcg=any('gcg.mlp' in k for k in state)).eval()
    x=torch.randn(1,3,112,112)
    with torch.inference_mode():net(x) # initialise lazy GCG only; all weights are then replaced
    net.load_state_dict(state,strict=True);net.eval()
    class Seven(torch.nn.Module):
        def __init__(self):super().__init__();self.net=net;self.register_buffer('order',torch.tensor(ORDER))
        def forward(self,x):return torch.softmax(self.net(x).index_select(1,self.order),dim=1)
    wrapper=Seven().eval()
    (OUT/'shared').mkdir(parents=True,exist_ok=True);path=OUT/'shared/emotion.onnx'
    torch.onnx.export(wrapper,x,path,input_names=['input_112'],output_names=['probs'],opset_version=17,dynamo=False)
    m=half_storage(onnx.load(path));m.ir_version=8;onnx.checker.check_model(m);onnx.save(m,path)
    cfg=dict(version='3.0',name='SWP-Lite++ · ICCE 2026',inputs=[dict(name='input_112',size=112)],output='probs',
        classes=CLASSES,classes_zh=ZH,mean=[.5]*3,std=[.5]*3,crop_scale=1.0,align='rotate',apply_softmax=False,
        model_file='../shared/emotion.onnx',gate=dict(min_confidence=0,weak_neutral=0,ema_alpha=.45,vote_window=3,hysteresis_frames=2),
        source=f'https://drive.google.com/uc?id={FILE_ID}',upstream_commit=UPSTREAM,source_sha256=SHA,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),license='Academic research and reproducibility; upstream README',training_performed=False)
    for key,flip in [('fast',False),('balanced',True)]:
        p=OUT/key;p.mkdir(exist_ok=True);(p/'config.json').write_text(json.dumps(dict(cfg,preset=key,tta_flip=flip),ensure_ascii=False,indent=2),encoding='utf-8')
    so=ort.SessionOptions();so.intra_op_num_threads=2;sess=ort.InferenceSession(str(path),so,providers=['CPUExecutionProvider'])
    errors=[]
    for seed in range(8):
        a=np.random.default_rng(seed).normal(size=(1,3,112,112)).astype(np.float32)
        p=sess.run(None,{'input_112':a})[0]
        with torch.inference_mode():q=wrapper(torch.from_numpy(a)).numpy()
        errors.append(float(np.max(abs(p-q))));np.testing.assert_allclose(p,q,atol=.002,rtol=.025)
        assert p.shape==(1,7) and np.isfinite(p).all() and abs(float(p.sum())-1)<1e-5
    ts=[]
    for i in range(30):
        t=time.perf_counter();sess.run(None,{'input_112':a})
        if i>4:ts.append((time.perf_counter()-t)*1000)
    report=dict(model=cfg['name'],source_sha256=SHA,upstream_commit=UPSTREAM,classes=CLASSES,training_performed=False,
        size_mb=path.stat().st_size/1e6,parameters=sum(p.numel() for p in wrapper.parameters()),max_reference_error=max(errors),
        cpu_median_ms=float(np.median(ts)),cpu_p95_ms=float(np.percentile(ts,95)),scope='GitHub Actions x86 CPU; not a phone measurement')
    (OUT/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    readme=urllib.request.urlopen(f'https://raw.githubusercontent.com/byc77/SWP-Lite-FER/{UPSTREAM}/README.md').read()
    (OUT/'SWP-Lite-README.md').write_bytes(readme)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
