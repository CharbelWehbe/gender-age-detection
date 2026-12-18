"""A ResNet-style CNN written from scratch and trained from random initialisation
(NO pretrained weights), with two output heads: gender (classification) and age (regression).
"""
import torch
import torch.nn as nn

AGE_SCALE = 10.0  # the age head predicts age / 10 (keeps both losses on a similar scale)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: lets the network re-weight its channels (cheap, helps accuracy)."""

    def __init__(self, ch, r=16):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, ch // r, 1), nn.ReLU(inplace=True),
                                nn.Conv2d(ch // r, ch, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class ResidualBlock(nn.Module):
    """conv-BN-ReLU-conv-BN (+SE) + shortcut, then ReLU."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False), nn.BatchNorm2d(out_ch),
            SEBlock(out_ch),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.shortcut(x))


class AgeGenderNet(nn.Module):
    """Input: normalised RGB face [N,3,128,128].  Output: (gender_logit [N], age_scaled [N])."""

    def __init__(self, widths=(64, 128, 256, 512), depths=(2, 2, 2, 2), dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(  # 128 -> 64
            nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True),
        )
        layers, in_ch = [], widths[0]
        for i, (w, d) in enumerate(zip(widths, depths)):  # 64 -> 32 -> 16 -> 8 -> 4
            for j in range(d):
                layers.append(ResidualBlock(in_ch, w, stride=2 if j == 0 else 1))
                in_ch = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.gender_head = nn.Linear(in_ch, 1)
        self.age_head = nn.Sequential(nn.Linear(in_ch, 256), nn.ReLU(inplace=True), nn.Dropout(dropout / 2),
                                      nn.Linear(256, 1))
        self._init_weights()

    def _init_weights(self):
        """Random 'from zero' initialisation (He/Kaiming), as required: no pretrained weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
        # zero-init the last BN of each residual branch: every block starts as identity -> stabler training
        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.zeros_(m.body[4].weight)
        nn.init.constant_(self.age_head[-1].bias, 33.0 / AGE_SCALE)  # start near the mean age

    def forward(self, x):
        f = self.dropout(self.pool(self.features(self.stem(x))).flatten(1))
        return self.gender_head(f).squeeze(1), self.age_head(f).squeeze(1)


def normalize(x01):
    """[0,1] RGB -> [-1,1]."""
    return (x01 - 0.5) / 0.5


class ExportWrapper(nn.Module):
    """Used for ONNX export: takes RGB float [0,1] faces, returns (P(female), age in years)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x01):
        g, a = self.model(normalize(x01))
        return torch.sigmoid(g), (a * AGE_SCALE).clamp(1, 100)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
