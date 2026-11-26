"""下载并合并三个公开表情数据集 -> 8 类统一标签, 96x96 RGB。

数据来源 (Hugging Face 镜像):
  * AffectNet  (Mauregato/affectnet_short)  8 类, 含 contempt
  * RAF-DB     (elipaluma/RAF-DB_Kaggle)     7 类, 已对齐人脸
  * FER+       (deanngkl/ferplus-7cls)       FER2013 经 10 人众包重新标注
"""
import io, os
import numpy as np, pandas as pd
from PIL import Image
from huggingface_hub import snapshot_download

CLASSES = ["anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CLASSES_ZH = ["生气", "轻蔑", "厌恶", "恐惧", "开心", "平静", "悲伤", "惊讶"]
SIZE = 96
RAW = "data/raw"

# 每个数据集原始标签 -> 统一标签
MAPS = {
    "affectnet": {0: "anger", 1: "surprise", 2: "contempt", 3: "happy", 4: "neutral", 5: "fear", 6: "sad", 7: "disgust"},
    "rafdb":     {1: "surprise", 2: "fear", 3: "disgust", 4: "happy", 5: "sad", 6: "anger", 7: "neutral"},
    "ferplus":   {0: "anger", 1: "disgust", 2: "fear", 3: "happy", 4: "neutral", 5: "sad", 6: "surprise"},
}
REPOS = {"affectnet": "Mauregato/affectnet_short", "rafdb": "elipaluma/RAF-DB_Kaggle", "ferplus": "deanngkl/ferplus-7cls"}

def load(name, file_glob):
    import glob, gc
    d = snapshot_download(REPOS[name], repo_type="dataset", local_dir=f"{RAW}/{REPOS[name].split('/')[0]}")
    Xs, ys = [], []
    for f in sorted(glob.glob(f"{d}/data/{file_glob}")):
        df = pd.read_parquet(f)
        X = np.empty((len(df), SIZE, SIZE, 3), np.uint8)
        for i, b in enumerate(df["image"]):
            X[i] = np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
        ys.append(np.array([CLASSES.index(MAPS[name][int(l)]) for l in df["label"]], dtype=np.int64))
        Xs.append(X); del df; gc.collect()
    return (Xs[0] if len(Xs) == 1 else np.concatenate(Xs)), np.concatenate(ys)

def split(X, y, fracs, seed=0):
    """按类别分层随机切分。"""
    rng = np.random.default_rng(seed); parts = [[] for _ in fracs]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0]); n = len(idx); s = 0
        for i, f in enumerate(fracs):
            e = n if i == len(fracs) - 1 else s + int(round(f * n)); parts[i].append(idx[s:e]); s = e
    return [np.concatenate(p) for p in parts]

def save(split_name, src, X, y):
    os.makedirs("data/parts", exist_ok=True)
    np.save(f"data/parts/{split_name}_{src}_X.npy", X); np.save(f"data/parts/{split_name}_{src}_y.npy", y)
    print(split_name, src, X.shape, np.bincount(y, minlength=8).tolist(), flush=True)

def main():
    # AffectNet: train -> train/val (9:1), 官方 val -> test
    X, y = load("affectnet", "train-*"); tr, va = split(X, y, [0.9, 0.1])
    save("train", "affectnet", X[tr], y[tr]); save("val", "affectnet", X[va], y[va]); del X
    X, y = load("affectnet", "val-*"); save("test", "affectnet", X, y); del X
    # RAF-DB: train -> train/val (9:1), 官方 test -> test
    X, y = load("rafdb", "train-*"); tr, va = split(X, y, [0.9, 0.1])
    save("train", "rafdb", X[tr], y[tr]); save("val", "rafdb", X[va], y[va]); del X
    X, y = load("rafdb", "test-*"); save("test", "rafdb", X, y); del X
    # FER+: 只有一个 split -> 8:1:1
    X, y = load("ferplus", "train-*"); tr, va, te = split(X, y, [0.8, 0.1, 0.1])
    save("train", "ferplus", X[tr], y[tr]); save("val", "ferplus", X[va], y[va]); save("test", "ferplus", X[te], y[te])

SOURCES = ["affectnet", "rafdb", "ferplus"]

def load_split(split_name, root="data/parts"):
    """读取某个 split 的全部来源, 返回 X, y, src(来源编号)。"""
    Xs, ys, ss = [], [], []
    for k, s in enumerate(SOURCES):
        y = np.load(f"{root}/{split_name}_{s}_y.npy"); ys.append(y); ss.append(np.full(len(y), k))
        Xs.append(np.load(f"{root}/{split_name}_{s}_X.npy"))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)

if __name__ == "__main__":
    main()
