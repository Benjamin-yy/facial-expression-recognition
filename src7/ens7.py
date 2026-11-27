"""比较单模型 / 翻转 TTA / 集成。val 选方案与权重, test 只做最终报告。
python src/ens7.py b0_u2 [b2_u2]   -> results/ens_report.json"""
import sys, json, numpy as np
sys.path.insert(0, 'src'); from data7 import CLASSES7, SOURCES
from sklearn.metrics import f1_score, classification_report
exps = sys.argv[1:]
vk, tk = np.load("results/val_keep.npy"), np.load("results/test_keep.npy")
yv, sv = np.load("results/val_y.npy")[vk], np.load("results/val_s.npy")[vk]
yt, st = np.load("results/test_y.npy")[tk], np.load("results/test_s.npy")[tk]
PV = {e: np.load(f"results/pv_{e}_val.npy")[vk] for e in exps}; PT = {e: np.load(f"results/pv_{e}_test.npy")[tk] for e in exps}
def m(p, y, s):
    pr = p.argmax(1)
    return dict(acc=round(float((pr == y).mean()), 4), macro_f1=round(float(f1_score(y, pr, average="macro")), 4), n=int(len(y)),
                per_class={CLASSES7[c]: round(float((pr[y == c] == c).mean()), 4) for c in range(7)},
                by_source={SOURCES[k]: {"acc": round(float((pr[s == k] == y[s == k]).mean()), 4), "n": int((s == k).sum())} for k in range(4)})
rep = {"val": {}, "test": {}}
cand = {}
for e in exps:
    cand[f"{e}"] = (PV[e][:, 0], PT[e][:, 0])
    cand[f"{e}+flipTTA"] = (PV[e].mean(1), PT[e].mean(1))   # val 只有 1 视图时与上面相同
if len(exps) == 2:
    a, b = exps; best = None
    for w in np.round(np.arange(0, 1.01, 0.1), 2):
        v = w * PV[a].mean(1) + (1 - w) * PV[b].mean(1); sc = m(v, yv, sv); k = (sc["acc"] + sc["macro_f1"]) / 2
        rep["val"][f"ens_w{w}"] = {"acc": sc["acc"], "macro_f1": sc["macro_f1"]}
        if best is None or k > best[0]: best = (k, w)
    w = best[1]; cand[f"ens({a}*{w}+{b}*{1 - w:.1f})+flipTTA"] = (w * PV[a].mean(1) + (1 - w) * PV[b].mean(1), w * PT[a].mean(1) + (1 - w) * PT[b].mean(1))
    rep["ens_weight"] = float(w)
for k, (v, t) in cand.items():
    rep["val"][k] = m(v, yv, sv); rep["test"][k] = m(t, yt, st)
po = np.load("results/old_test_probs7.npy")[tk]; rep["test"]["old_model"] = m(po, yt, st)
sel = max(cand, key=lambda k: (rep["val"][k]["acc"] + rep["val"][k]["macro_f1"]) / 2); rep["selected_by_val"] = sel
np.save("results/final_test_probs.npy", cand[sel][1])
rep["selected_report"] = classification_report(yt, cand[sel][1].argmax(1), target_names=CLASSES7, digits=4, output_dict=True)
json.dump(rep, open("results/ens_report.json", "w"), indent=1)
for k in cand: print(f"{k:45s} val acc {rep['val'][k]['acc']:.4f} F1 {rep['val'][k]['macro_f1']:.4f} | test acc {rep['test'][k]['acc']:.4f} F1 {rep['test'][k]['macro_f1']:.4f}")
print("old test", rep["test"]["old_model"]["acc"], rep["test"]["old_model"]["macro_f1"], "| selected:", sel)
