import sys, io, json, hashlib, numpy as np
sys.path.insert(0, 'src'); from data7 import *
from PIL import Image
def h(x): return hashlib.md5(np.asarray(Image.open(io.BytesIO(x)).convert('L').resize((24, 24), Image.BILINEAR)).tobytes()).hexdigest()
H = {}
for s in SOURCES:
    for k, (b, y) in load(s).items(): H[(s, k)] = [h(x) for x in b]
trs = {x for (s, k), v in H.items() if k == 'train' for x in v}
vas = {x for (s, k), v in H.items() if k == 'val' for x in v}
val_keep = np.concatenate([[x not in trs for x in H[(s, 'val')]] for s in SOURCES])
test_keep = np.concatenate([[x not in trs and x not in vas for x in H[(s, 'test')]] for s in SOURCES])
# 测试集内部重复也只保留第一个
seen = set(); tk = []
allt = [x for s in SOURCES for x in H[(s, 'test')]]
for keep, x in zip(test_keep, allt):
    tk.append(bool(keep and x not in seen)); seen.add(x)
test_keep = np.array(tk)
np.save('results/val_keep.npy', val_keep); np.save('results/test_keep.npy', test_keep)
print('val keep', val_keep.sum(), '/', len(val_keep), ' test keep', test_keep.sum(), '/', len(test_keep))
