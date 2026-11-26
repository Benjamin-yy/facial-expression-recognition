"""下载 FER2013 数据集 (Hugging Face 镜像) 并转换为 numpy 数组。"""
import io, os
import numpy as np, pandas as pd
from PIL import Image
from huggingface_hub import hf_hub_download

REPO = "Aaryan333/fer2013_train_publicTest_privateTest"
FILES = {
    "train": "data/train-00000-of-00001-5eab84e1c6a2fc27.parquet",
    "val":   "data/publicTest-00000-of-00001-f41bb7384b8aad6e.parquet",   # PublicTest 作为验证集
    "test":  "data/privateTest-00000-of-00001-4b8a0715cf1b7560.parquet",  # PrivateTest 作为测试集
}
CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

def main(out="data/fer2013.npz"):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    arrays = {}
    for split, f in FILES.items():
        df = pd.read_parquet(hf_hub_download(REPO, f, repo_type="dataset", local_dir="data/raw"))
        X = np.stack([np.array(Image.open(io.BytesIO(d["bytes"])).convert("L").resize((48, 48)))
                      for d in df["image"]]).astype(np.uint8)
        y = df["label"].to_numpy().astype(np.int64)
        arrays[f"X_{split}"], arrays[f"y_{split}"] = X, y
        print(split, X.shape, np.bincount(y, minlength=7))
    np.savez_compressed(out, **arrays)
    print("saved ->", out)

if __name__ == "__main__":
    main()
