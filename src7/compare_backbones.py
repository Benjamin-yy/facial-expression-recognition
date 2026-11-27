"""候选 backbone 快速对比: 冻结特征 + 逻辑回归 (小样本), 以及 HSEmotion 原始头的零样本 7 类准确率。"""
import sys, json, time, numpy as np, torch
sys.path.insert(0, 'src'); from data7 import *; from backbone import *
from sklearn.linear_model import LogisticRegression
torch.set_num_threads(2); rng = np.random.default_rng(0)
tr_b, tr_y, va_b, va_y = [], [], [], []
for s in SOURCES:
    d = load(s)
    b, y = d['train']; i = rng.choice(len(y), {'affectnet': 900, 'rafdb': 500, 'ferplus': 800, 'expw': 300}[s], replace=False)
    tr_b += [b[j] for j in i]; tr_y += list(y[i])
    b, y = d['val']; i = rng.choice(len(y), {'affectnet': 600, 'rafdb': 300, 'ferplus': 450, 'expw': 150}[s], replace=False)
    va_b += [b[j] for j in i]; va_y += list(y[i])
tr_y, va_y = np.array(tr_y), np.array(va_y); res = {}
map7 = [HSE8.index(c) for c in CLASSES7]
for name in sys.argv[1:]:
    m, head = load_backbone(name); t = time.time()
    def feats(bl):
        out = []
        with torch.no_grad():
            for i in range(0, len(bl), 64): out.append(m(to_tensor(bl[i:i + 64], ARCH[name][1])).numpy())
        return np.concatenate(out)
    Ftr, Fva = feats(tr_b), feats(va_b)
    r = {'extract_sec': round(time.time() - t)}
    if head is not None:
        lg = Fva @ head[0].numpy().T + head[1].numpy(); r['zero_shot_acc7'] = float((lg[:, map7].argmax(1) == va_y).mean())
    clf = LogisticRegression(max_iter=2000, C=0.5, class_weight='balanced').fit(Ftr, tr_y)
    r['linear_probe_acc'] = float((clf.predict(Fva) == va_y).mean()); res[name] = r
    print(name, r, flush=True)
import os; old = json.load(open('results/backbone_compare.json')) if os.path.exists('results/backbone_compare.json') else {}; old.update(res); json.dump(old, open('results/backbone_compare.json', 'w'), indent=1)
