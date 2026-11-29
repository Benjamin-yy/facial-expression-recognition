"""Reproducible external seven-class benchmark. Evaluation only; no fitting."""
import hashlib, io, json, time, urllib.request
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, onnxruntime as ort
from PIL import Image

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent.parent
URL='https://huggingface.co/datasets/abhilash88/fer2013-enhanced/resolve/main/test.parquet'
SHA='fbca18a77454be53f0cf114482b421c354a0076d50a9f6f6f4771f9cae224aae'
CLASSES=['anger','disgust','fear','happiness','sadness','surprise','neutral']

def main():
    raw=urllib.request.urlopen(URL,timeout=180).read()
    assert hashlib.sha256(raw).hexdigest()==SHA
    rows=pq.read_table(io.BytesIO(raw)).to_pylist()
    print('Dataset columns',list(rows[0]),flush=True)
    by={k:[] for k in range(7)}
    for i,r in enumerate(rows): by[int(r['emotion'])].append(i)
    rng=np.random.default_rng(20261129)
    chosen=sorted(int(i) for ids in by.values() for i in rng.choice(ids,min(100,len(ids)),replace=False))
    selected=[r for r in rows if r['Usage']=='PrivateTest']
    print('Original PrivateTest rows:',len(selected),flush=True)
    images=[]
    for r in selected:
        pixels=np.fromstring(r['pixels'],dtype=np.uint8,sep=' ').reshape(48,48)
        images.append(Image.fromarray(pixels).convert('RGB'))
    truth=np.array([r['emotion'] for r in selected]);report={}
    for name,folder in [('CMNet-AffectNet7',ROOT/'model/cmnet-affectnet7'),('CMNet-RAFDB',ROOT/'model/cmnet-rafdb'),('LowRes-SWSL',ROOT/'model/lowres')]:
        cfg=json.loads((folder/'config.json').read_text(encoding='utf-8'))
        so=ort.SessionOptions();so.intra_op_num_threads=2
        sess=ort.InferenceSession(str(folder/cfg.get('model_file','emotion.onnx')),so,providers=['CPUExecutionProvider'])
        mean=np.array(cfg['mean'],np.float32).reshape(1,3,1,1);std=np.array(cfg['std'],np.float32).reshape(1,3,1,1)
        mapping=[cfg['classes'].index(c) for c in CLASSES]
        predictions=[];elapsed=[]
        for img in images:
            feed={i['name']:(np.array(img.resize((i['size'],i['size']),Image.Resampling.BILINEAR),np.float32).transpose(2,0,1)[None]/255-mean)/std for i in cfg['inputs']}
            t=time.perf_counter();p=sess.run([cfg['output']],feed)[0][0]
            if cfg.get('tta_flip'):
                p=(p+sess.run([cfg['output']],{n:np.ascontiguousarray(x[:,:,:,::-1]) for n,x in feed.items()})[0][0])*.5
            elapsed.append((time.perf_counter()-t)*1000)
            predictions.append(int(np.argmax(p[mapping])))
        conf=np.zeros((7,7),np.int64)
        for a,b in zip(truth,predictions):conf[a,b]+=1
        tp=np.diag(conf);precision=tp/np.maximum(1,conf.sum(0));recall=tp/np.maximum(1,conf.sum(1))
        f1=2*precision*recall/np.maximum(1e-12,precision+recall)
        report[name]=dict(accuracy=float(tp.sum()/len(truth)),macro_f1=float(f1.mean()),recall=recall.tolist(),confusion=conf.tolist(),median_cpu_ms=float(np.median(elapsed)))
        print(name,json.dumps(report[name]),flush=True)
    result=dict(dataset=URL,dataset_sha256=SHA,selection_seed=20261129,selected_indices=chosen,
        class_order=CLASSES,examples=len(selected),per_class=np.bincount(truth,minlength=7).tolist(),results=report,
        scope='External cross-dataset evaluation of released checkpoints. Images are cropped faces resized directly. Only original FER2013 PrivateTest rows from a SHA256-pinned mirror are scored. No v2.0/v2.2 scores are used. Cross-dataset, cropped-image evaluation; not phone-camera accuracy.',
        training=False)
    (ROOT/'model/accuracy.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
