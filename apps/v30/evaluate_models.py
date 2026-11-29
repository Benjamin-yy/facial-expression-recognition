"""Full original FER2013 PrivateTest evaluation. No training and no historical B0/B2 reference."""
import hashlib,io,json,time,urllib.request
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,onnxruntime as ort
from PIL import Image
ROOT=Path(__file__).resolve().parent
DATASET="abhilash88/fer2013-enhanced"
def get(url):return urllib.request.urlopen(url,timeout=240).read()
def metrics(truth,pred):
    matrix=np.zeros((7,7),np.int64)
    for a,b in zip(truth,pred):matrix[a,b]+=1
    tp=np.diag(matrix);precision=tp/np.maximum(1,matrix.sum(0));recall=tp/np.maximum(1,matrix.sum(1))
    f1=2*precision*recall/np.maximum(1e-12,precision+recall)
    accuracy=float(tp.sum()/len(truth));n=len(truth);z=1.96;center=(accuracy+z*z/(2*n))/(1+z*z/n);margin=z*np.sqrt(accuracy*(1-accuracy)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(accuracy=accuracy,macro_f1=float(f1.mean()),per_class_recall=recall.tolist(),per_class_f1=f1.tolist(),confusion=matrix.tolist(),accuracy_wilson_95=[float(center-margin),float(center+margin)])
def main():
    repo=json.loads(get(f"https://huggingface.co/api/datasets/{DATASET}"));rev=repo["sha"]
    metadata=json.loads(get(f"https://huggingface.co/api/datasets/{DATASET}/tree/{rev}?recursive=true"))
    files=[x for x in metadata if x["path"] in ["train.parquet","validation.parquet","test.parquet"]]
    assert len(files)==3,files
    selected=[];hashes={}
    for file in files:
        raw=get(f"https://huggingface.co/datasets/{DATASET}/resolve/{rev}/"+file["path"])
        digest=hashlib.sha256(raw).hexdigest()
        assert digest==file["lfs"]["oid"]
        hashes[file["path"]]=digest
        rows=pq.read_table(io.BytesIO(raw),columns=["sample_id","pixels","Usage","emotion"]).to_pylist()
        selected += [r for r in rows if r["Usage"]=="PrivateTest"]
    selected.sort(key=lambda r:r["sample_id"])
    assert len({r["sample_id"] for r in selected})==len(selected)
    assert len(selected)==3589,len(selected)
    print("ORIGINAL_PRIVATETEST_EXAMPLES",len(selected),flush=True)
    images=[Image.fromarray(np.fromstring(r["pixels"],dtype=np.uint8,sep=" ").reshape(48,48)).convert("RGB") for r in selected]
    truth=[int(r["emotion"]) for r in selected];results={}
    for key,folder in [("CMNet-AffectNet7",ROOT/"model/cmnet-affectnet7"),("SWSL-LowResolution",ROOT/"model/lowres")]:
        cfg=json.loads((folder/"config.json").read_text(encoding="utf-8"));so=ort.SessionOptions();so.intra_op_num_threads=2
        sess=ort.InferenceSession(str(folder/"emotion.onnx"),so,providers=["CPUExecutionProvider"])
        mean=np.array(cfg["mean"],np.float32).reshape(1,3,1,1);std=np.array(cfg["std"],np.float32).reshape(1,3,1,1);pred=[];times=[]
        for i,img in enumerate(images):
            feed={x["name"]:(np.asarray(img.resize((x["size"],)*2,Image.Resampling.BILINEAR),np.float32).transpose(2,0,1)[None]/255-mean)/std for x in cfg["inputs"]}
            start=time.perf_counter();p=sess.run(["probs"],feed)[0][0];times.append((time.perf_counter()-start)*1000);pred.append(int(p.argmax()))
            if i%1000==0:print("EVAL_PROGRESS",key,i,flush=True)
        results[key]=dict(metrics(truth,pred),cpu_median_ms=float(np.median(times)),cpu_p95_ms=float(np.percentile(times,95)),onnx_sha256=cfg["sha256"])
        print("HELDOUT_RESULT",key,json.dumps(results[key]),flush=True)
    report=dict(dataset=DATASET,revision=rev,files_sha256=hashes,original_usage="PrivateTest",examples=len(selected),
        classes=["anger","disgust","fear","happiness","sadness","surprise","neutral"],counts=np.bincount(truth,minlength=7).tolist(),
        results=results,training_performed=False,scope="Full original FER2013 PrivateTest recovered from the mirror's three re-split partitions. Cropped grayscale images; not a phone-camera accuracy measurement. Upstream pretraining overlap cannot be exhaustively audited.",
        historical_b0_b2_scores_used=False)
    (ROOT/"model/accuracy.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("BENCHMARK_REPORT_BEGIN");print(json.dumps(report,indent=2));print("BENCHMARK_REPORT_END")
if __name__=="__main__":main()
