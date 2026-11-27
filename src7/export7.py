"""把冻结的 HSEmotion 前半部分 + 微调后的尾部拼成完整模型, 导出 ONNX, 并与 PyTorch 对比误差。"""
import sys, os, json, numpy as np, torch, torch.nn as nn, timm
sys.path.insert(0, 'src'); from train7 import Tail; from backbone import load_backbone
exp = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "export/emotion.onnx"
ck = torch.load(f"ckpt/{exp}_best.pt", weights_only=False); a = ck["args"]
tail = Tail(a["backbone"], a["unfreeze"], a["drop"]); tail.load_state_dict(ck["model"]); tail.eval()
m, _ = load_backbone(a["backbone"])
m.blocks[5][len(m.blocks[5]) - 1] = tail.b53; m.blocks[6] = tail.b6; m.conv_head = tail.conv_head; m.bn2 = tail.bn2
m.reset_classifier(7); m.classifier = tail.fc; m.eval()
# 自检: 完整模型 == 缓存特征路径
from backbone import ARCH; S = ARCH[a["backbone"]][1]; x = torch.randn(2, 3, S, S)
with torch.no_grad():
    h = m.bn1(m.conv_stem(x))
    for i in range(5): h = m.blocks[i](h)
    for j in range(len(m.blocks[5]) - 1): h = m.blocks[5][j](h)
    d0 = float((m(x) - tail(h)).abs().max())
os.makedirs(os.path.dirname(out), exist_ok=True)
torch.onnx.export(m, x, out, input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
import onnxruntime as ort
yo = ort.InferenceSession(out).run(None, {"input": x.numpy()})[0]
with torch.no_grad(): yt = m(x).numpy()
info = dict(exp=exp, full_vs_tail_diff=d0, onnx_vs_torch_max_abs_diff=float(np.abs(yo - yt).max()), size_mb=round(os.path.getsize(out) / 1e6, 2),
            input=f"Nx3x{S}x{S} RGB, resize to {S} (bilinear), x/255, mean [0.485,0.456,0.406], std [0.229,0.224,0.225]",
            classes=["happy", "sad", "anger", "fear", "surprise", "disgust", "contempt"])
print(json.dumps(info, indent=1)); json.dump(info, open("results/onnx_export.json", "w"), indent=1)
torch.save(m.state_dict(), "export/final_full_model_state_dict.pt")
