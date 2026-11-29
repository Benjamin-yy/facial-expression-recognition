from pathlib import Path
import gdown,hashlib,torch
out=Path("cm-checkpoints");out.mkdir(exist_ok=True)
gdown.download_folder(url="https://drive.google.com/drive/folders/1kPUbCKoDKesxbpubPTxedD3DWsGGJ1qj",output=str(out)+"/",quiet=False,remaining_ok=True)
for p in out.rglob("*"):
    if p.is_file():
        print("CM_FILE",str(p),p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
        if p.suffix==".pth":
            print("CM_GLOBALS",str(p),torch.serialization.get_unsafe_globals_in_checkpoint(p),flush=True)
