import torch.nn as nn

def conv_block(cin, cout, n_convs=2, dropout=0.2):
    layers = []
    for i in range(n_convs):
        layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, bias=False),
                   nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers, nn.MaxPool2d(2), nn.Dropout(dropout))

class EmotionCNN(nn.Module):
    """轻量 VGG 风格 CNN：输入 1x48x48 灰度人脸，输出 7 类表情 logits。"""
    def __init__(self, num_classes=7, widths=(24, 48, 96, 192)):
        super().__init__()
        w = widths
        self.features = nn.Sequential(
            conv_block(1, w[0], n_convs=1, dropout=0.1),
            conv_block(w[0], w[1]), conv_block(w[1], w[2]), conv_block(w[2], w[3]))  # -> w3 x 3 x 3
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(w[3] * 9, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))
