"""7 类数据: 复用 fer8 的原始 parquet 与完全相同的切分(同 seed), 丢弃 neutral; 另加 ExpW 子集。
返回 PIL-可解码的原始字节, 由特征提取脚本按 backbone 需要的尺寸 resize。"""
import io, glob, zipfile, hashlib
import numpy as np, pandas as pd

RAW8 = "/workspace/work/fer8/data/raw"
CLASSES7 = ["happy", "sad", "anger", "fear", "surprise", "disgust", "contempt"]
CLASSES7_ZH = ["开心", "悲伤", "生气", "恐惧", "惊讶", "厌恶", "轻蔑"]
SOURCES = ["affectnet", "rafdb", "ferplus", "expw"]
# 与 fer8/src/prepare_data.py 完全一致的 8 类映射
CLASSES8 = ["anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
MAPS = {
    "affectnet": {0: "anger", 1: "surprise", 2: "contempt", 3: "happy", 4: "neutral", 5: "fear", 6: "sad", 7: "disgust"},
    "rafdb":     {1: "surprise", 2: "fear", 3: "disgust", 4: "happy", 5: "sad", 6: "anger", 7: "neutral"},
    "ferplus":   {0: "anger", 1: "disgust", 2: "fear", 3: "happy", 4: "neutral", 5: "sad", 6: "surprise"},
}
DIRS = {"affectnet": "Mauregato", "rafdb": "elipaluma", "ferplus": "deanngkl"}

def split(y, fracs, seed=0):   # 与 fer8 相同的分层切分
    rng = np.random.default_rng(seed); parts = [[] for _ in fracs]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0]); n = len(idx); s = 0
        for i, f in enumerate(fracs):
            e = n if i == len(fracs) - 1 else s + int(round(f * n)); parts[i].append(idx[s:e]); s = e
    return [np.concatenate(p) for p in parts]

def _pq(name, g):
    import pyarrow.parquet as pq, pyarrow as pa, gc
    b, labels = [], []
    for f in sorted(glob.glob(f"{RAW8}/{DIRS[name]}/data/{g}")):
        t = pq.read_table(f, columns=["image", "label"])
        b += t.column("image").combine_chunks().field("bytes").to_pylist(); labels += t.column("label").to_pylist()
        del t; gc.collect(); pa.default_memory_pool().release_unused()
    y8 = np.array([CLASSES8.index(MAPS[name][int(l)]) for l in labels])
    return b, y8

def _keep(b, y8, idx):
    """按 fer8 的顺序取 idx, 去掉 neutral, 映射到 7 类。"""
    out_b, out_y = [], []
    for i in idx:
        c = CLASSES8[y8[i]]
        if c == "neutral": continue
        out_b.append(b[i]); out_y.append(CLASSES7.index(c))
    return out_b, np.array(out_y, np.int64)

def load(source):
    """返回 {split: (bytes_list, y7)}; 切分与 fer8 一致, 测试集 = 旧测试集去掉 neutral。"""
    if source == "affectnet":
        b, y = _pq("affectnet", "train-*"); tr, va = split(y, [0.9, 0.1])
        bt, yt = _pq("affectnet", "val-*")
        return {"train": _keep(b, y, tr), "val": _keep(b, y, va), "test": _keep(bt, yt, np.arange(len(yt)))}
    if source == "rafdb":
        b, y = _pq("rafdb", "train-*"); tr, va = split(y, [0.9, 0.1])
        bt, yt = _pq("rafdb", "test-*")
        return {"train": _keep(b, y, tr), "val": _keep(b, y, va), "test": _keep(bt, yt, np.arange(len(yt)))}
    if source == "ferplus":
        b, y = _pq("ferplus", "train-*"); tr, va, te = split(y, [0.8, 0.1, 0.1])
        return {"train": _keep(b, y, tr), "val": _keep(b, y, va), "test": _keep(b, y, te)}
    if source == "expw":
        z = zipfile.ZipFile("/workspace/work/fer7/raw/expw_sub.zip")
        m = {"happy": "happy", "sad": "sad", "angry": "anger", "fear": "fear", "surprise": "surprise", "disgust": "disgust"}
        names = sorted(n for n in z.namelist() if n.lower().endswith(".jpg") and n.split("/")[1] in m)
        b = [z.read(n) for n in names]; y = np.array([CLASSES7.index(m[n.split("/")[1]]) for n in names])
        tr, va, te = split(y, [0.7, 0.15, 0.15], seed=1)
        return {k: ([b[i] for i in ix], y[ix]) for k, ix in zip(["train", "val", "test"], [tr, va, te])}

def md5(bts): return hashlib.md5(bts).hexdigest()

class Packed:
    """磁盘上打包的图片字节 (mmap), 按需取出, 避免把整个数据集读进内存。"""
    def __init__(self, path):
        self.mm = np.load(path + "_bytes.npy", mmap_mode="r"); self.off = np.load(path + "_off.npy")
    def __len__(self): return len(self.off) - 1
    def __getitem__(self, i):
        if isinstance(i, slice): return [self[j] for j in range(*i.indices(len(self)))]
        return self.mm[self.off[i]:self.off[i + 1]].tobytes()

PACK = "/workspace/work/fer7/packed"
def load_packed(source):
    import os
    out = {}
    for sp in ("train", "val", "test"):
        p = f"{PACK}/{source}_{sp}"
        if not os.path.exists(p + "_y.npy"): return None
        out[sp] = (Packed(p), np.load(p + "_y.npy"))
    return out

def pack_all():
    import os, gc; os.makedirs(PACK, exist_ok=True)
    for s in SOURCES:
        if load_packed(s) is not None: continue
        d = load(s)
        for sp, (b, y) in d.items():
            off = np.cumsum([0] + [len(x) for x in b]).astype(np.int64)
            np.save(f"{PACK}/{s}_{sp}_bytes.npy", np.frombuffer(b"".join(b), np.uint8)); np.save(f"{PACK}/{s}_{sp}_off.npy", off)
            np.save(f"{PACK}/{s}_{sp}_y.npy", y)
        del d; gc.collect(); print("packed", s, flush=True)
