"""在缓存特征上微调 HSEmotion EfficientNet-B0 的最后几层 + 7 类头 (断点续训)。
python src/train7.py --exp e1 --epochs 12 --lr 3e-4 --ls 0.1 --unfreeze 2"""
import argparse, glob, json, math, os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
sys.path.insert(0, 'src'); from data7 import CLASSES7, SOURCES; from backbone import HSE8, ARCH
from sklearn.metrics import f1_score

def load_feats(root, sp):
    """把分块特征合并成一个 .npy (只做一次), 之后用 mmap 读取, 多个实验进程共享页缓存。"""
    fx, fy, fs_ = f"{root}/{sp}_ALL_X.npy", f"{root}/{sp}_ALL_y.npy", f"{root}/{sp}_ALL_s.npy"
    if not os.path.exists(fs_):
        parts = []
        for k, s in enumerate(SOURCES):
            fs = sorted(glob.glob(f"{root}/{sp}_{s}_[0-9][0-9][0-9].npy"))
            y = np.load(f"{root}/{sp}_{s}_y.npy"); n = sum(np.load(f, mmap_mode="r").shape[0] for f in fs)
            assert n == len(y), (s, sp, n, len(y)); parts.append((fs, y, k))
        N = sum(len(p[1]) for p in parts); shp = np.load(parts[0][0][0], mmap_mode="r").shape[1:]
        X = np.lib.format.open_memmap(fx + ".tmp.npy", mode="w+", dtype=np.float16, shape=(N,) + shp); i = 0
        for fs, y, k in parts:
            for f in fs:
                a = np.load(f); X[i:i + len(a)] = a; i += len(a)
        X.flush(); del X; os.rename(fx + ".tmp.npy", fx)
        np.save(fy, np.concatenate([p[1] for p in parts])); np.save(fs_, np.concatenate([np.full(len(p[1]), p[2]) for p in parts]))
    return np.load(fx, mmap_mode="r"), np.load(fy), np.load(fs_)

class Tail(nn.Module):
    def __init__(self, name, unfreeze=2, drop=0.3):
        super().__init__()
        m = timm.create_model(ARCH[name][0], pretrained=False, num_classes=0)
        c = torch.load(f"/workspace/work/fer7/weights/{name}_sd.pt"); m.load_state_dict(c["backbone"])
        self.b53, self.b6, self.conv_head, self.bn2 = m.blocks[5][-1], m.blocks[6], m.conv_head, m.bn2
        self.drop = nn.Dropout(drop); self.fc = nn.Linear(m.num_features, 7)
        hw = c["head_w"][:8]; hb = c["head_b"][:8]   # va_mtl 头有 10 维 (8 类 + VA), 只取前 8
        idx = [HSE8.index(k) for k in CLASSES7]
        with torch.no_grad(): self.fc.weight.copy_(hw[idx]); self.fc.bias.copy_(hb[idx])
        frozen = [self.b53] if unfreeze < 2 else []
        if unfreeze < 1: frozen += [self.b6, self.conv_head, self.bn2]
        for mod in frozen:
            for p in mod.parameters(): p.requires_grad = False
        self.frozen = frozen
    def train(self, mode=True):
        super().train(mode)
        for mod in self.frozen: mod.eval()
        return self
    def forward(self, x):
        x = self.bn2(self.conv_head(self.b6(self.b53(x))))
        return self.fc(self.drop(x.mean((2, 3))))

def predict(model, X, bs=512):
    model.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i + bs].astype(np.float32))
            P.append(sum(model(x[:, v]).softmax(1) for v in range(x.shape[1])) / x.shape[1])   # 多视图 (原图+翻转) 平均 = TTA
    return torch.cat(P).numpy()

def scores(p, y, s):
    pr = p.argmax(1)
    return dict(acc=float((pr == y).mean()), macro_f1=float(f1_score(y, pr, average="macro")),
                by_source={SOURCES[k]: float((pr[s == k] == y[s == k]).mean()) for k in np.unique(s)},
                per_class={CLASSES7[c]: float((pr[y == c] == c).mean()) for c in range(7)})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True); ap.add_argument("--backbone", default="enet_b0_8_best_vgaf")
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--ls", type=float, default=0.1)
    ap.add_argument("--cw", type=float, default=0.5, help="类别权重 = (N/n_c)^cw, 0 表示不加权")
    ap.add_argument("--unfreeze", type=int, default=2); ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--mixup", type=float, default=0.0); ap.add_argument("--fdrop", type=float, default=0.1, help="特征图随机遮挡概率")
    ap.add_argument("--max_hours", type=float, default=10); ap.add_argument("--train_split", default="train")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(0); np.random.seed(0)
    root = f"feats/{a.backbone}"; os.makedirs("ckpt", exist_ok=True)
    Xtr, ytr, _ = load_feats(root, a.train_split); Xva, yva, sva = load_feats(root, "val")
    dmask = np.load("results/val_keep.npy") if os.path.exists("results/val_keep.npy") and len(np.load("results/val_keep.npy")) == len(yva) else np.ones(len(yva), bool)
    Xva, yva, sva = np.ascontiguousarray(Xva[dmask]), yva[dmask], sva[dmask]
    print("train", Xtr.shape, "val", Xva.shape, flush=True)
    model = Tail(a.backbone, a.unfreeze, a.drop)
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc")]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": model.fc.parameters(), "lr": a.head_lr}], weight_decay=a.wd)
    steps = math.ceil(len(Xtr) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.head_lr], epochs=a.epochs, steps_per_epoch=steps, pct_start=0.1)
    cnt = np.bincount(ytr, minlength=7).astype(np.float32); w = torch.tensor((cnt.sum() / cnt) ** a.cw); w = w / (w * torch.tensor(cnt / cnt.sum())).sum()
    crit = nn.CrossEntropyLoss(weight=w if a.cw > 0 else None, label_smoothing=a.ls)
    ck = f"ckpt/{a.exp}_last.pt"; start, best, hist = 0, -1, []
    if os.path.exists(ck):
        c = torch.load(ck, weights_only=False); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        start, best, hist = c["epoch"], c["best"], c["hist"]; print("resume", start, flush=True)
    ytr_t = torch.from_numpy(ytr); T0 = time.time()
    for ep in range(start, a.epochs):
        model.train(); t0 = time.time(); g = torch.Generator().manual_seed(ep); perm = torch.randperm(len(Xtr), generator=g).numpy(); tl = 0
        for i in range(0, len(perm), a.bs):
            idx = np.sort(perm[i:i + a.bs]); v = np.random.randint(0, Xtr.shape[1], len(idx))
            x = torch.from_numpy(Xtr[idx, v].astype(np.float32)); yb = ytr_t[idx]
            if a.fdrop > 0:   # 随机遮挡 7x7 特征图上的一块 3x3 区域 (类 cutout)
                msk = torch.ones_like(x[:, :1]); sel = np.where(np.random.rand(len(idx)) < a.fdrop)[0]
                for j in sel:
                    r, c_ = np.random.randint(0, 5, 2); msk[j, :, r:r + 3, c_:c_ + 3] = 0
                x = x * msk
            if a.mixup > 0 and np.random.rand() < 0.5:
                lam = float(np.random.beta(a.mixup, a.mixup)); pi = torch.randperm(len(idx))
                out = model(lam * x + (1 - lam) * x[pi]); loss = lam * crit(out, yb) + (1 - lam) * crit(out, yb[pi])
            else:
                out = model(x); loss = crit(out, yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(idx)
        p = predict(model, Xva); sc = scores(p, yva, sva); sel_score = (sc["acc"] + sc["macro_f1"]) / 2
        rec = dict(epoch=ep + 1, train_loss=round(tl / len(Xtr), 4), val=sc, select=round(sel_score, 4), sec=round(time.time() - t0)); hist.append(rec)
        print(json.dumps(rec), flush=True)
        if sel_score > best:
            best = sel_score; torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep + 1, "val": sc}, f"ckpt/{a.exp}_best.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep + 1, best=best, hist=hist), ck)
        json.dump(dict(args=vars(a), hist=hist, best_select=best), open(f"results/exp_{a.exp}.json", "w"), indent=1)
        if (time.time() - T0) / 3600 > a.max_hours: break
    print("TRAIN DONE", a.exp, "best", best, flush=True)

if __name__ == "__main__":
    main()
