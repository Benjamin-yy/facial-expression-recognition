"""Inspect official 2026 SWP-Lite++ released checkpoints; no training."""
from pathlib import Path
import gdown,hashlib,torch,json
out=Path("apps/v30/_swp");out.mkdir(exist_ok=True)
files=gdown.download_folder(url="https://drive.google.com/drive/folders/1AZ8xEU1li87C68uFwHVv2lXZH1tuhLG4",output=str(out)+"/",quiet=False,remaining_ok=True)
for p in out.rglob("*"):
    if p.is_file():
        print("CHECKPOINT_FILE",str(p),p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
        if p.suffix in [".pth",".pt"]:
            try:
                ckpt=torch.load(p,map_location="cpu",weights_only=True)
                print("CHECKPOINT_KEYS",list(ckpt)[:40])
                state=ckpt.get("model",ckpt.get("state_dict",ckpt))
                print("STATE_KEYS",[(k,list(v.shape)) for k,v in state.items() if hasattr(v,"shape")][:10])
            except Exception as e:print("CHECKPOINT_READ",str(e)[:2000],flush=True)
