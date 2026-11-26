"""在测试集 (AffectNet val + RAF-DB test + FER+ 10%) 上评估: 准确率、分来源准确率、分类报告、混淆矩阵、训练曲线。"""
import json, os, sys
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, f1_score
sys.path.insert(0, os.path.dirname(__file__))
from model import build_model
from train import predict
from prepare_data import load_split, CLASSES, SOURCES

def main():
    torch.set_num_threads(os.cpu_count())
    ck = torch.load("models/best_model.pt", weights_only=False)
    m = build_model(pretrained=False); m.load_state_dict(ck["model"])
    X, y, src = load_split("test"); p = predict(m, X).argmax(1).numpy()
    acc = float((p == y).mean())
    metrics = {"test_acc": round(acc, 4), "test_count": int(len(y)),
               "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
               "by_source": {s: {"acc": round(float((p[src == k] == y[src == k]).mean()), 4), "n": int((src == k).sum())}
                             for k, s in enumerate(SOURCES)},
               "report": classification_report(y, p, target_names=CLASSES, digits=4, output_dict=True)}
    print(classification_report(y, p, target_names=CLASSES, digits=4))
    print(json.dumps({k: v for k, v in metrics.items() if k != "report"}, indent=1))
    os.makedirs("results", exist_ok=True); json.dump(metrics, open("results/metrics.json", "w"), indent=1)
    os.makedirs("docs/model", exist_ok=True)
    json.dump({k: metrics[k] for k in ["test_acc", "test_count", "macro_f1", "by_source"]}, open("docs/model/metrics.json", "w"))
    cm = confusion_matrix(y, p); cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(8)); ax.set_yticks(range(8)); ax.set_xticklabels(CLASSES, rotation=45, ha="right"); ax.set_yticklabels(CLASSES)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > .5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Test confusion matrix (acc={acc:.3f}, n={len(y)})")
    fig.colorbar(im); fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=130)
    h = json.load(open("results/history.json")); e = [r["epoch"] for r in h]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(e, [r["train_loss"] for r in h], marker="o"); ax[0].set_title("Train loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(e, [r["train_acc"] for r in h], marker="o", label="train")
    ax[1].plot(e, [r["val_acc"] for r in h], marker="o", label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend(); fig.tight_layout(); fig.savefig("results/training_curves.png", dpi=130)

if __name__ == "__main__":
    main()
