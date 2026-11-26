"""训练表情识别 CNN。支持断点续训：python src/train.py --epochs 25 --chunk 6"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from model import EmotionCNN

MEAN, STD = 0.5077, 0.2550   # FER2013 训练集像素均值/标准差 (0-1 尺度)

def to_tensor(X):
    return ((torch.from_numpy(X).float() / 255.0 - MEAN) / STD).unsqueeze(1)

def augment(x):
    """随机水平翻转 + 随机平移裁剪(pad 4) + 小角度旋转/缩放。"""
    b = x.size(0)
    flip = torch.rand(b) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    ang = (torch.rand(b) - 0.5) * 2 * math.radians(12)
    sc = 1 + (torch.rand(b) - 0.5) * 0.2
    tx, ty = (torch.rand(b) - 0.5) * 0.2, (torch.rand(b) - 0.5) * 0.2
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)

@torch.no_grad()
def evaluate(model, X, y, bs=512, tta=True):
    model.eval(); preds = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]; logits = model(xb).softmax(1)
        if tta: logits = logits + model(xb.flip(3)).softmax(1)
        preds.append(logits.argmax(1))
    p = torch.cat(preds); return (p == y).float().mean().item(), p

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fer2013.npz")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--chunk", type=int, default=0, help="本次最多训练几个 epoch (0=全部)")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ckpt", default="models/checkpoint.pt")
    ap.add_argument("--out", default="models/best_model.pt")
    a = ap.parse_args()
    torch.manual_seed(0); torch.set_num_threads(os.cpu_count())
    d = np.load(a.data)
    Xtr, ytr = to_tensor(d["X_train"]), torch.from_numpy(d["y_train"])
    Xva, yva = to_tensor(d["X_val"]), torch.from_numpy(d["y_val"])
    model = EmotionCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=5e-4)
    steps = math.ceil(len(Xtr) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs, steps_per_epoch=steps)
    start, best, hist = 0, 0.0, []
    if os.path.exists(a.ckpt):
        c = torch.load(a.ckpt, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        start, best, hist = c["epoch"], c["best"], c["hist"]
        torch.set_rng_state(c["rng"]); print(f"resume from epoch {start}, best val {best:.4f}")
    # 轻度类别加权，缓解 Disgust 类样本过少
    cnt = torch.bincount(ytr, minlength=7).float()
    crit = nn.CrossEntropyLoss(weight=(cnt.sum() / cnt) ** 0.3 / ((cnt.sum() / cnt) ** 0.3).mean(),
                               label_smoothing=0.1)
    end = a.epochs if a.chunk == 0 else min(a.epochs, start + a.chunk)
    for ep in range(start, end):
        model.train(); t0 = time.time(); perm = torch.randperm(len(Xtr)); tl = tc = 0
        for i in range(0, len(Xtr), a.bs):
            idx = perm[i:i + a.bs]; xb, yb = augment(Xtr[idx]), ytr[idx]
            out = model(xb); loss = crit(out, yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(idx); tc += (out.argmax(1) == yb).sum().item()
        va, _ = evaluate(model, Xva, yva)
        rec = dict(epoch=ep + 1, train_loss=tl / len(Xtr), train_acc=tc / len(Xtr), val_acc=va,
                   lr=sched.get_last_lr()[0], sec=time.time() - t0)
        hist.append(rec); print(json.dumps(rec), flush=True)
        if va > best:
            best = va; torch.save({"model": model.state_dict(), "mean": MEAN, "std": STD,
                                   "classes": ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]}, a.out)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep + 1, best=best, hist=hist, rng=torch.get_rng_state()), a.ckpt)
    os.makedirs("results", exist_ok=True)
    json.dump(hist, open("results/history.json", "w"), indent=1)
    print("done epochs", end, "best val", best)

if __name__ == "__main__":
    main()
