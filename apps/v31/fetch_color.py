"""Predeclared, subject-disjoint colour-video audit. No fitting or test-set model selection."""
import io,json,hashlib,urllib.request,urllib.error,time,threading,struct,zlib,zipfile,concurrent.futures,tempfile
from pathlib import Path
import numpy as np,cv2
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"color_data"
# Fixed before observing any predictions: speech, video-only, statement 01, repetition 01.
# All seven target emotions; calm is excluded rather than relabelled as neutral.
# Actors 01-08 are selection only; actors 09-24 are held out.
PROTOCOL=dict(dataset="RAVDESS",doi="10.5281/zenodo.1188976",license="CC-BY-NC-SA-4.0",
    modality="02",channel="01",statement="01",repetition="01",excluded_emotions=["02"],
    frame_fractions=[.4,.5,.6],selection_actors=list(range(1,9)),test_actors=list(range(9,25)),
    expected_clips=312,expected_test_clips=208,
    selection_rule="Choose highest selection macro-F1; within 0.02 prefer smaller checkpoint. Holdout never selects a model.",
    scope="Posed, controlled, colour speech videos; not AffectNet/RAF-DB and not phone-camera field accuracy.")
CLASSES=["anger","disgust","fear","happiness","sadness","surprise","neutral"]
LABEL={"01":6,"03":3,"04":4,"05":0,"06":2,"07":1,"08":5}
_lock=threading.Lock();_last=0
def request(url,start=None,end=None):
    global _last
    for attempt in range(6):
        with _lock:
            now=time.monotonic();delay=max(0,_last+.7-now)
            if delay:time.sleep(delay)
            _last=time.monotonic()
        h={"User-Agent":"EmoNexus/3.1 noncommercial reproducible validation"}
        if start is not None:h["Range"]=f"bytes={start}-{end}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers=h),timeout=180) as r:
                if start is not None:assert r.status==206,("Range unsupported",r.status)
                return r.read()
        except (urllib.error.URLError,TimeoutError) as e:
            if attempt==5:raise
            time.sleep(min(30,2**attempt))
class RangeFile:
    def __init__(self,url,length):self.url=url;self.length=length;self.pos=0
    def seekable(self):return True
    def seek(self,n,whence=0):
        self.pos=n if whence==0 else self.pos+n if whence==1 else self.length+n
        return self.pos
    def tell(self):return self.pos
    def read(self,n=-1):
        if n<0:n=self.length-self.pos
        n=min(n,self.length-self.pos)
        if n<=0:return b""
        b=request(self.url,self.pos,self.pos+n-1);assert len(b)==n
        self.pos+=n;return b
def member(url,total,info):
    n=30+len(info.filename.encode())+len(info.extra)+info.compress_size+4096
    b=request(url,info.header_offset,min(total-1,info.header_offset+n-1))
    assert b[:4]==b"PK\x03\x04"
    namelen,extralen=struct.unpack_from("<HH",b,26)
    comp=b[30+namelen+extralen:30+namelen+extralen+info.compress_size]
    raw=zlib.decompress(comp,-15) if info.compress_type==8 else comp
    assert len(raw)==info.file_size and zlib.crc32(raw)&0xffffffff==info.CRC
    return raw
def actor(a,file):
    url=f"https://zenodo.org/records/1188976/files/{file['key']}?download=1"
    rf=RangeFile(url,file["size"])
    z=zipfile.ZipFile(rf);infos=[]
    for info in z.infolist():
        p=Path(info.filename)
        if p.suffix.lower()!=".mp4":continue
        parts=p.stem.split("-")
        if len(parts)!=7:continue
        mod,channel,emotion,intensity,statement,rep,who=parts
        if mod=="02" and channel=="01" and emotion in LABEL and statement=="01" and rep=="01":
            infos.append((info,parts))
    assert len(infos)==13,(a,len(infos))
    result=[]
    for info,parts in sorted(infos,key=lambda x:x[0].filename):
        path=OUT/(Path(info.filename).stem+".npz")
        if path.exists():
            d=np.load(path);result.append(dict(name=Path(info.filename).name,actor=a,label=LABEL[parts[2]],sha256=str(d["video_sha256"]),crc32=info.CRC));continue
        raw=member(url,file["size"],info)
        with tempfile.NamedTemporaryFile(suffix=".mp4") as t:
            t.write(raw);t.flush();cap=cv2.VideoCapture(t.name)
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));frames=[]
            for frac in PROTOCOL["frame_fractions"]:
                cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,int((count-1)*frac)))
                ok,bgr=cap.read();assert ok,(info.filename,count,frac)
                # Preserve colour and frame coordinates; app detector will perform the crop.
                h,w=bgr.shape[:2];scale=min(1,960/max(h,w))
                if scale<1:bgr=cv2.resize(bgr,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
                frames.append(bgr)
            cap.release()
        digest=hashlib.sha256(raw).hexdigest()
        np.savez_compressed(path,frames=np.stack(frames),video_sha256=digest)
        result.append(dict(name=Path(info.filename).name,actor=a,label=LABEL[parts[2]],sha256=digest,crc32=info.CRC))
    print("COLOR_ACTOR_READY",a,len(result),flush=True)
    return result
def main():
    OUT.mkdir(exist_ok=True)
    metadata=json.loads(request("https://zenodo.org/api/records/1188976"))
    assert metadata["doi"]==PROTOCOL["doi"]
    assert metadata["metadata"]["license"]["id"]=="cc-by-nc-sa-4.0"
    files={int(f["key"].removeprefix("Video_Speech_Actor_").removesuffix(".zip")):f for f in metadata["files"] if f["key"].startswith("Video_Speech_Actor_")}
    entries=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for rows in ex.map(lambda a:actor(a,files[a]),range(1,25)):entries.extend(rows)
    assert len(entries)==PROTOCOL["expected_clips"]
    report=dict(protocol=PROTOCOL,entries=sorted(entries,key=lambda x:x["name"]),
        source_archives=[dict(name=files[a]["key"],checksum=files[a]["checksum"],bytes=files[a]["size"]) for a in range(1,25)],
        integrity="Each downloaded ZIP member passed CRC32 and uncompressed length checks; member SHA256 recorded. Full archive MD5 not computed for HTTP-range downloads.")
    (OUT/"manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("COLOR_DATA_READY",len(entries),flush=True)
if __name__=="__main__":main()
