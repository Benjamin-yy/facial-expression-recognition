import io, numpy as np, torch, timm
from PIL import Image
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
SIZE = 224
# HSEmotion 8 类输出顺序 -> 我们 7 类的索引
HSE8 = ["anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

ARCH = {"enet_b0_8_best_vgaf": ("tf_efficientnet_b0", 224), "enet_b0_8_va_mtl": ("tf_efficientnet_b0", 224),
        "enet_b2_8": ("tf_efficientnet_b2", 260), "imagenet": ("tf_efficientnet_b0", 224)}
def load_backbone(name):
    m = timm.create_model(ARCH[name][0], pretrained=False, num_classes=0)
    if name == "imagenet":
        from huggingface_hub import hf_hub_download
        import safetensors.torch as st
        p = hf_hub_download("timm/tf_efficientnet_b0.ns_jft_in1k", "model.safetensors", cache_dir="/workspace/work/fer7/weights/hf")
        sd = st.load_file(p); sd = {k: v for k, v in sd.items() if not k.startswith("classifier")}
        m.load_state_dict(sd); head = None
    else:
        c = torch.load(f"/workspace/work/fer7/weights/{name}_sd.pt"); m.load_state_dict(c["backbone"]); head = (c["head_w"], c["head_b"])
    return m.eval(), head

def to_tensor(bytes_list, size=SIZE):
    X = np.stack([np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((size, size), Image.BILINEAR), np.float32) for b in bytes_list])
    X = (X / 255.0 - MEAN) / STD
    return torch.from_numpy(X.transpose(0, 3, 1, 2).copy())
