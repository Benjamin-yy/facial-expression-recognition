"""在去重后的 7 类测试集上评估新模型, 并与旧模型同口径对比。python src/evaluate7.py <exp>"""
import sys, json, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, 'src'); from data7 import CLASSES7, SOURCES; from train7 import Tail, load_feats, predict
from sklearn.metrics import f1_score, confusion_matrix, classification_report
torch.set_num_threads(2)
exp = sys.argv[1]; ck = torch.load(f"ckpt/{exp}_best.pt", weights_only=False); a = ck["args"]
model = Tail(a["backbone"], a["unfreeze"], a["drop"]); model.load_state_dict(ck["model"])
X, y, s = load_feats(f"feats/{a['backbone']}", "test"); keep = np.load("results/test_keep.npy"); assert len(keep) == len(y)
p_new = predict(model, X); np.save(f"results/test_probs_{exp}.npy", p_new)
p_old = np.load("results/old_test_probs7.npy"); y_old = np.load("results/old_test_y7.npy"); assert (y_old == y).all()
def metr(p, msk):
    pr = p[msk].argmax(1); yy = y[msk]; ss = s[msk]
    return dict(acc=round(float((pr == yy).mean()), 4), macro_f1=round(float(f1_score(yy, pr, average="macro")), 4), n=int(msk.sum()),
                per_class={CLASSES7[c]: {"acc": round(float((pr[yy == c] == c).mean()), 4), "n": int((yy == c).sum())} for c in range(7)},
                by_source={SOURCES[k]: {"acc": round(float((pr[ss == k] == yy[ss == k]).mean()), 4), "n": int((ss == k).sum())} for k in range(len(SOURCES))})
clean = keep & (s != SOURCES.index("affectnet"))
res = {"exp": exp, "epoch": ck["epoch"], "args": a,
       "new": metr(p_new, keep), "old": metr(p_old, keep),
       "new_no_affectnet": metr(p_new, clean), "old_no_affectnet": metr(p_old, clean)}
json.dump(res, open(f"results/test_{exp}.json", "w"), indent=1, ensure_ascii=False)
for k in ["new", "old", "new_no_affectnet", "old_no_affectnet"]:
    r = res[k]; print(k, r["n"], "acc", r["acc"], "F1", r["macro_f1"], {q: v["acc"] for q, v in r["by_source"].items()})
print("per-class new", {q: v["acc"] for q, v in res["new"]["per_class"].items()})
print("per-class old", {q: v["acc"] for q, v in res["old"]["per_class"].items()})
if len(sys.argv) > 2:
    pr = p_new[keep].argmax(1); yy = y[keep]
    print(classification_report(yy, pr, target_names=CLASSES7, digits=4))
    cm = confusion_matrix(yy, pr); cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(7)); ax.set_yticks(range(7)); ax.set_xticklabels(CLASSES7, rotation=45, ha="right"); ax.set_yticklabels(CLASSES7)
    for i in range(7):
        for j in range(7): ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > .5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"7-class test (acc={res['new']['acc']:.3f}, n={res['new']['n']})")
    fig.colorbar(im); fig.tight_layout(); fig.savefig("results/confusion_matrix_7cls.png", dpi=130)
