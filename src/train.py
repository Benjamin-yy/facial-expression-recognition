"""训练 8 类表情识别模型 (断点续训):  python src/train.py --epochs 10 --chunk 2"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from model import build_model
from prepare_data import load_split, CLASSES, SOURCES

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def to_input(Xu8):
    """uint8 NHWC -> 归一化 float NCHW"""
    x = torch.from_numpy(np.ascontiguousarray(Xu8)).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN) / STD

def augment(x):
    b = x.size(0)
    x = torch.where((torch.rand(b) < 0.5)[:, None, None, None], x.flip(3), x)            # 水平翻转
    ang = (torch.rand(b) - 0.5) * 2 * math.radians(15); sc = 1 + (torch.rand(b) - 0.5) * 0.25
    tx, ty = (torch.rand(b) - 0.5) * 0.2, (torch.rand(b) - 0.5) * 0.2
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    # 亮度/对比度抖动 + 随机灰度 (让彩色与灰度数据域对齐)
    x = x * (1 + (torch.rand(b, 1, 1, 1) - 0.5) * 0.4) + (torch.rand(b, 1, 1, 1) - 0.5) * 0.4
    g = x.mean(1, keepdim=True).expand_as(x)
    x = torch.where((torch.rand(b) < 0.25)[:, None, None, None], g, x)
    # 随机擦除
    for i in torch.nonzero(torch.rand(b) < 0.25).flatten().tolist():
        h, w = np.random.randint(10, 35, 2); y0, x0 = np.random.randint(0, 96 - h), np.random.randint(0, 96 - w)
        x[i, :, y0:y0 + h, x0:x0 + w] = 0
    return x

@torch.no_grad()
def predict(model, X, bs=256, tta=True):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xb = to_input(X[i:i + bs]); p = model(xb).softmax(1)
        if tta: p = (p + model(xb.flip(3)).softmax(1)) / 2
        out.append(p)
    return torch.cat(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--bs", type=int, default=96); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ckpt", default="models/checkpoint.pt"); ap.add_argument("--out", default="models/best_model.pt")
    a = ap.parse_args(); os.makedirs("models", exist_ok=True); os.makedirs("results", exist_ok=True)
    torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(os.cpu_count())
    Xtr, ytr, _ = load_split("train"); Xva, yva, sva = load_split("val"); ytr_t = torch.from_numpy(ytr)
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = math.ceil(len(Xtr) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs, steps_per_epoch=steps, pct_start=0.15)
    start, best, hist = 0, 0.0, []
    if os.path.exists(a.ckpt):
        c = torch.load(a.ckpt, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        start, best, hist = c["epoch"], c["best"], c["hist"]; print(f"resume from epoch {start}, best {best:.4f}")
    cnt = torch.bincount(ytr_t, minlength=8).float(); w = (cnt.sum() / cnt) ** 0.5; w = w / w.mean()
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    end = a.epochs if a.chunk == 0 else min(a.epochs, start + a.chunk)
    for ep in range(start, end):
        model.train(); t0 = time.time(); perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(ep))
        tl = tc = 0
        for i in range(0, len(Xtr), a.bs):
            idx = perm[i:i + a.bs].numpy(); idx.sort()
            xb, yb = augment(to_input(Xtr[idx])), ytr_t[idx]
            out = model(xb); loss = crit(out, yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(idx); tc += (out.argmax(1) == yb).sum().item()
        pv = predict(model, Xva).argmax(1).numpy(); va = float((pv == yva).mean())
        per_src = {s: float((pv[sva == k] == yva[sva == k]).mean()) for k, s in enumerate(SOURCES)}
        rec = dict(epoch=ep + 1, train_loss=tl / len(Xtr), train_acc=tc / len(Xtr), val_acc=va, val_by_source=per_src,
                   sec=round(time.time() - t0))
        hist.append(rec); print(json.dumps(rec), flush=True)
        if va > best:
            best = va; torch.save({"model": model.state_dict(), "classes": CLASSES, "input_size": 96,
                                   "mean": MEAN.flatten().tolist(), "std": STD.flatten().tolist()}, a.out)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep + 1, best=best, hist=hist), a.ckpt)
        json.dump(hist, open("results/history.json", "w"), indent=1)
    print("finished epochs", end, "of", a.epochs, "best val", round(best, 4), flush=True)

if __name__ == "__main__":
    main()
