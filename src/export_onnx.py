"""导出最佳模型为 ONNX (供网页 onnxruntime-web 使用) 并验证与 PyTorch 输出一致。"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from model import build_model

def main(out="docs/model/emotion.onnx"):
    ck = torch.load("models/best_model.pt", weights_only=False)
    m = build_model(pretrained=False); m.load_state_dict(ck["model"]); m.eval()
    x = torch.randn(2, 3, 96, 96); os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.onnx.export(m, x, out, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    import onnxruntime as ort
    y = ort.InferenceSession(out).run(None, {"input": x.numpy()})[0]
    print("max abs diff vs torch:", float(np.abs(y - m(x).detach().numpy()).max()), "size MB:", os.path.getsize(out) / 1e6)

if __name__ == "__main__":
    main()
