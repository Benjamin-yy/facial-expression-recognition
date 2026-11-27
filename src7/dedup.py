import sys, io, json, hashlib, numpy as np
sys.path.insert(0, 'src'); from data7 import *
from PIL import Image
H = {}
for s in SOURCES:
    d = load(s)
    for k, (b, y) in d.items():
        hs = [hashlib.md5(np.asarray(Image.open(io.BytesIO(x)).convert('L').resize((24, 24), Image.BILINEAR)).tobytes()).hexdigest() for x in b]
        H[(s, k)] = hs
tr = {}; 
for (s, k), hs in H.items():
    if k != 'test':
        for h in hs: tr[h] = (s, k)
out = {}
for (s, k), hs in H.items():
    if k == 'test':
        dup = [i for i, h in enumerate(hs) if h in tr]; out[s] = dup
        print(s, 'test', len(hs), 'dup-with-train/val', len(dup))
    if k == 'val':
        trs = {h for (s2, k2), h2 in H.items() if k2 == 'train' for h in h2}
        print(s, 'val dup with train', sum(h in trs for h in hs))
json.dump(out, open('results/test_dups.json', 'w'))
