"""把每张图过一遍冻结的 HSEmotion EfficientNet-B0 前半部分 (stem..blocks[5][:3]), 缓存 192x7x7 特征 (fp16)。
视图: 原图 + 水平翻转。断点续跑: 已存在的块跳过。用法: python src/extract.py enet_b0_8_best_vgaf"""
import sys, os, time, json, numpy as np, torch
sys.path.insert(0, 'src'); from data7 import *; from backbone import *
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
name = sys.argv[1]; TRAIN_VIEWS = int(sys.argv[2]) if len(sys.argv) > 2 else 2; BS = 16 if "b2" in name else 64; OUT = f"feats/{name}"; os.makedirs(OUT, exist_ok=True)
m, _ = load_backbone(name)
import resource
print("start", flush=True)
def trunk(x):
    x = m.bn1(m.conv_stem(x))
    for i in range(5): x = m.blocks[i](x)
    for j in range(len(m.blocks[5]) - 1): x = m.blocks[5][j](x)
    return x
CH = 1024
order = [(sp, s) for s in SOURCES for sp in ("val", "test", "train")]
cache = {}
for sp, s in order:
    if s not in cache: cache = None; cache = {s: (load_packed(s) or load(s))}; print("loaded", s, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)
    b, y = cache[s][sp]; np.save(f"{OUT}/{sp}_{s}_y.npy", y)
    for c0 in range(0, len(b), CH):
        f = f"{OUT}/{sp}_{s}_{c0 // CH:03d}.npy"
        if os.path.exists(f): continue
        t = time.time(); outs = []
        with torch.no_grad():
            for i in range(c0, min(len(b), c0 + CH), BS):  # BS 张 x (原图 + 翻转)
                x = to_tensor(b[i:i + BS], ARCH[name][1])
                if sp in ("train", "val") and TRAIN_VIEWS == 1: outs.append(trunk(x)[:, None].half().numpy()); continue
                o = trunk(torch.cat([x, x.flip(3)]))
                n = len(x); outs.append(torch.stack([o[:n], o[n:]], 1).half().numpy())   # [n, 2views, C,H,W]
        np.save(f + ".tmp.npy", np.concatenate(outs)); os.rename(f + ".tmp.npy", f)
        print(sp, s, c0, len(b), f"{time.time() - t:.0f}s", "maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)
print("EXTRACT DONE", flush=True)
