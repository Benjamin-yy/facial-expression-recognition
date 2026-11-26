"""在 PrivateTest 测试集上评估最佳模型，输出准确率、分类报告、混淆矩阵和训练曲线。"""
import json, os, sys
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
sys.path.insert(0, os.path.dirname(__file__))
from model import EmotionCNN
from train import to_tensor, evaluate

def main():
    ck = torch.load("models/best_model.pt", weights_only=False)
    m = EmotionCNN(); m.load_state_dict(ck["model"]); classes = ck["classes"]
    d = np.load("data/fer2013.npz"); os.makedirs("results", exist_ok=True); metrics = {}
    for split in ["val", "test"]:
        X, y = to_tensor(d[f"X_{split}"]), torch.from_numpy(d[f"y_{split}"])
        acc, p = evaluate(m, X, y); metrics[f"{split}_acc"] = round(acc, 4)
        if split == "test":
            rep = classification_report(y, p, target_names=classes, digits=4, output_dict=True)
            metrics["test_report"] = rep
            print(classification_report(y, p, target_names=classes, digits=4))
            cm = confusion_matrix(y, p); cmn = cm / cm.sum(1, keepdims=True)
            fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(cmn, cmap="Blues")
            ax.set_xticks(range(7)); ax.set_yticks(range(7))
            ax.set_xticklabels(classes, rotation=45, ha="right"); ax.set_yticklabels(classes)
            for i in range(7):
                for j in range(7):
                    ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center",
                            color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            ax.set_title(f"FER2013 PrivateTest confusion matrix (acc={acc:.4f})")
            fig.colorbar(im); fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=130)
    print(json.dumps({k: v for k, v in metrics.items() if k != "test_report"}))
    json.dump(metrics, open("results/metrics.json", "w"), indent=1)
    h = json.load(open("results/history.json")); e = [r["epoch"] for r in h]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(e, [r["train_loss"] for r in h]); ax[0].set_title("Train loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(e, [r["train_acc"] for r in h], label="train"); ax[1].plot(e, [r["val_acc"] for r in h], label="val (PublicTest)")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig("results/training_curves.png", dpi=130)

if __name__ == "__main__":
    main()
