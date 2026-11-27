"""导出最终网页模型: 1 或 2 个微调后的 HSEmotion 模型, 图内含水平翻转 TTA 与集成, 输出 7 类概率。
python src/export_final.py out.onnx b0_u2:0.5 b2_u2:0.5
输入: input_<S> (N,3,S,S) RGB, x/255, ImageNet mean/std; 输出 probs (N,7) 顺序 = CLASSES7"""
import sys, os, io, json, numpy as np, torch, torch.nn as nn
sys.path.insert(0, 'src'); from train7 import Tail; from backbone import load_backbone, ARCH, to_tensor
from data7 import CLASSES7, SOURCES, load_packed
torch.set_num_threads(2)
out = sys.argv[1]; specs = [(x.split(":")[0], float(x.split(":")[1])) for x in sys.argv[2:]]

def full_model(exp):
    ck = torch.load(f"ckpt/{exp}_best.pt", weights_only=False); a = ck["args"]
    tail = Tail(a["backbone"], a["unfreeze"], a["drop"]); tail.load_state_dict(ck["model"]); tail.eval()
    m, _ = load_backbone(a["backbone"])
    m.blocks[5][len(m.blocks[5]) - 1] = tail.b53; m.blocks[6] = tail.b6; m.conv_head = tail.conv_head; m.bn2 = tail.bn2
    m.reset_classifier(7); m.classifier = tail.fc; return m.eval(), ARCH[a["backbone"]][1]

class Ens(nn.Module):
    def __init__(self):
        super().__init__(); ms = [full_model(e) for e, _ in specs]
        self.ms = nn.ModuleList([x[0] for x in ms]); self.sizes = [x[1] for x in ms]; self.w = [w for _, w in specs]
    def forward(self, *xs):
        p = 0
        for m, x, w in zip(self.ms, xs, self.w):
            n = x.shape[0]; pr = m(torch.cat([x, torch.flip(x, [3])])).softmax(1)
            p = p + w * (pr[:n] + pr[n:]) / 2
        return p
E = Ens().eval()
sizes = E.sizes; names = [f"input_{s}" for s in sizes]
xs = tuple(torch.randn(2, 3, s, s) for s in sizes)
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
torch.onnx.export(E, xs, out, input_names=names, output_names=["probs"],
                  dynamic_axes={**{n: {0: "batch"} for n in names}, "probs": {0: "batch"}}, opset_version=17, dynamo=False)
import onnxruntime as ort
sess = ort.InferenceSession(out)
yo = sess.run(None, {n: x.numpy() for n, x in zip(names, xs)})[0]
with torch.no_grad(): yt = E(*xs).numpy()
# 端到端: 真实测试图片 (原始字节) -> ONNX, 与缓存特征路径的概率比较
d = load_packed("rafdb")["test"][0]; imgs = [d[i] for i in range(16)]
feeds = {n: to_tensor(imgs, s).numpy() for n, s in zip(names, sizes)}
pe = sess.run(None, feeds)[0]
off = sum(len(np.load(f"results/test_y.npy")[np.load("results/test_s.npy") == k]) for k in range(SOURCES.index("rafdb")))
pc = sum(w * np.load(f"results/pv_{e}_test.npy")[off:off + 16].mean(1) for e, w in specs)
info = dict(models=specs, input_sizes=sizes, onnx_vs_torch_max_abs_diff=float(np.abs(yo - yt).max()),
            onnx_vs_cached_pipeline_max_abs_diff_16_real_imgs=float(np.abs(pe - pc).max()), argmax_agree=float((pe.argmax(1) == pc.argmax(1)).mean()),
            size_mb=round(os.path.getsize(out) / 1e6, 2), classes=CLASSES7)
print(json.dumps(info, indent=1)); json.dump(info, open("results/onnx_export.json", "w"), indent=1)
