import torch.nn as nn, torchvision

NUM_CLASSES = 8

def build_model(pretrained=True):
    """ImageNet 预训练 MobileNetV3-Small, 替换分类头为 8 类。轻量 (~1.5M 参数), 适合浏览器实时推理。"""
    w = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.mobilenet_v3_small(weights=w)
    m.classifier[2] = nn.Dropout(0.3)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, NUM_CLASSES)
    return m
