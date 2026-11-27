"""对某个实验的 best ckpt, 输出 val/test 每个视图的概率 [N, V, 7] (V=2: 原图+翻转; b2 的 val 只有 1 视图)。
python src/probs7.py <exp> [threads]"""
import sys, numpy as np, torch
sys.path.insert(0, 'src'); from train7 import Tail, load_feats
exp = sys.argv[1]; torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
ck = torch.load(f"ckpt/{exp}_best.pt", weights_only=False); a = ck["args"]
model = Tail(a["backbone"], a["unfreeze"], a["drop"]); model.load_state_dict(ck["model"]); model.eval()
for sp in ("val", "test"):
    X, y, s = load_feats(f"feats/{a['backbone']}", sp); P = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            x = torch.from_numpy(X[i:i + 256].astype(np.float32))
            P.append(torch.stack([model(x[:, v]).softmax(1) for v in range(x.shape[1])], 1))
    P = torch.cat(P).numpy(); np.save(f"results/pv_{exp}_{sp}.npy", P); np.save(f"results/{sp}_y.npy", y); np.save(f"results/{sp}_s.npy", s)
    print(exp, sp, P.shape, "epoch", ck["epoch"], flush=True)
