"""旧模型 (fer8 MobileNetV3-Small 96x96, 8 类) 在新 7 类测试集上同口径评估: 去掉 neutral 输出后在 7 类中取最大。"""
import sys, io, json, numpy as np, torch
sys.path.insert(0, 'src'); sys.path.insert(0, '/workspace/work/fer8/src')
from data7 import *; from model import build_model
from train import predict   # fer8 的 predict (含翻转 TTA)
from PIL import Image
from sklearn.metrics import f1_score
torch.set_num_threads(2)
ck = torch.load('/workspace/work/fer8/models/best_model.pt', weights_only=False)
m = build_model(pretrained=False); m.load_state_dict(ck['model'])
Xs, ys = [], []
for s in SOURCES[:3]:
    X = np.load(f'/workspace/work/fer8/data/parts/test_{s}_X.npy'); y8 = np.load(f'/workspace/work/fer8/data/parts/test_{s}_y.npy')
    keep = y8 != CLASSES8.index('neutral'); Xs.append(X[keep]); ys.append(np.array([CLASSES7.index(CLASSES8[c]) for c in y8[keep]]))
b, y = load('expw')['test']
Xs.append(np.stack([np.asarray(Image.open(io.BytesIO(x)).convert('RGB').resize((96, 96), Image.BILINEAR)) for x in b])); ys.append(y)
X = np.concatenate(Xs); y = np.concatenate(ys)
y_new = np.concatenate([np.load(f'feats/enet_b0_8_va_mtl/test_{s}_y.npy') for s in SOURCES]) if len(sys.argv) < 2 else None
p8 = predict(m, X).numpy()
p7 = p8[:, [CLASSES8.index(c) for c in CLASSES7]]
np.save('results/old_test_probs7.npy', p7); np.save('results/old_test_y7.npy', y)
print('n', len(y), 'acc(7, all incl. dups)', float((p7.argmax(1) == y).mean()))
