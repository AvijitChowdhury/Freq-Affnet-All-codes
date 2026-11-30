"""Freq-AFFNet (Section 2.4, Table 3), its ablation variants and the re-trained baselines of Table 12.

Every model returns (logits, f_deep) where f_deep is the 512-d feature of Eq. (20) that feeds PCA + SVM.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ convolutions
class FreqTimeConv(nn.Module):
    """Eq. (2): Y = act(BN(W_t * (W_f * X))). W_f is k x 1 (frequency = image rows), W_t is 1 x k (time)."""

    def __init__(self, cin, cout, k=3, stride=1, act=True):
        super().__init__()
        self.conv_f = nn.Conv2d(cin, cout, (k, 1), stride=(stride, 1), padding=(k // 2, 0), bias=False)
        self.conv_t = nn.Conv2d(cout, cout, (1, k), stride=(1, stride), padding=(0, k // 2), bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv_t(self.conv_f(x))))


class StdConv(nn.Module):
    """Isotropic k x k convolution (ablation 'w/o FreqTimeConv' and standard ResNet-FPN)."""

    def __init__(self, cin, cout, k=3, stride=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SE(nn.Module):
    """Eqs. (7)-(8), reduction r = 16, bias-free as in Table 3."""

    def __init__(self, c, r=16):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, c // r, bias=False), nn.ReLU(inplace=True),
                                nn.Linear(c // r, c, bias=False), nn.Sigmoid())

    def forward(self, x):
        s = self.fc(x.mean((2, 3)))
        return x * s[:, :, None, None]


class ResBlock(nn.Module):
    """Eqs. (5)-(6): F1 = Conv(x, s); F2 = Conv(F1); Y = ReLU(SE(F2) + D(x))."""

    def __init__(self, cin, cout, stride, conv, se):
        super().__init__()
        self.c1 = conv(cin, cout, 3, stride, act=True)
        self.c2 = conv(cout, cout, 3, 1, act=False)
        self.se = SE(cout) if se else nn.Identity()
        self.down = nn.Identity()
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.se(self.c2(self.c1(x))) + self.down(x))


# ------------------------------------------------------------------ pyramid
class PPM(nn.Module):
    """Eqs. (12)-(14): pooled branches {1,2,3,6} -> concat -> 1x1 fusion (BN, ReLU) -> 1x1 projection."""

    def __init__(self, c=256, sizes=(1, 2, 3, 6)):
        super().__init__()
        self.sizes = sizes
        self.branches = nn.ModuleList([nn.Conv2d(c, c, 1, bias=False) for _ in sizes])
        self.fusion = nn.Sequential(nn.Conv2d(c * (len(sizes) + 1), 2 * c, 1, bias=False),
                                    nn.BatchNorm2d(2 * c), nn.ReLU(inplace=True))
        self.proj_out = nn.Conv2d(2 * c, c, 1, bias=False)

    def forward(self, x):
        h, w = x.shape[-2:]
        outs = [x]
        for s, conv in zip(self.sizes, self.branches):
            q = conv(F.adaptive_avg_pool2d(x, s))
            outs.append(F.interpolate(q, size=(h, w), mode="bilinear", align_corners=False))
        return self.proj_out(self.fusion(torch.cat(outs, 1)))


class AFF(nn.Module):
    """Eqs. (15)-(17): Y = ReLU(BN(Conv1x1(X_cat))); W_att = sigmoid(BN(Conv3x3(Y))); X_fused = Y * W_att."""

    def __init__(self, cin=1024, cout=512):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.att = nn.Sequential(nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.Sigmoid())

    def forward(self, x):
        y = self.reduce(x)
        self.last_attention = None
        a = self.att(y)
        if not self.training:
            self.last_attention = a.detach()
        return y * a


class StaticFusion(nn.Module):
    """Ablation 'w/o AFF': the same concatenation with a fixed 1x1 projection, no attention."""

    def __init__(self, cin=1024, cout=512):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.reduce(x)


class Head(nn.Module):
    """Eqs. (18)-(20) + training classifier: GAP -> FC(512)+BN+ReLU -> Dropout(0.3) -> Linear(C)."""

    def __init__(self, cin, n_classes, dropout=0.3, dim=512):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(cin, dim), nn.BatchNorm1d(dim), nn.ReLU(inplace=True))
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(dim, n_classes)

    def forward(self, x):
        if x.dim() == 4:
            x = x.mean((2, 3))
        f = self.drop(self.fc(x))
        return self.cls(f), f


# ------------------------------------------------------------------ Freq-AFFNet
VARIANTS = {
    #               conv     SE per layer 1-4             PPM    AFF
    "freqaffnet":  ("ftc", (False, False, True, True), True, True),
    "no_ftc":      ("std", (False, False, True, True), True, True),
    "no_se":       ("ftc", (False, False, False, False), True, True),
    "uniform_se":  ("ftc", (True, True, True, True), True, True),
    "no_ppm":      ("ftc", (False, False, True, True), False, True),
    "no_aff":      ("ftc", (False, False, True, True), True, False),
    "resnet_fpn":  ("std", (False, False, False, False), False, False),   # standard ResNet-FPN baseline
}


class FreqAFFNet(nn.Module):
    def __init__(self, n_classes, variant="freqaffnet", dropout=0.3, fpn_dim=256):
        super().__init__()
        conv_kind, se, use_ppm, use_aff = VARIANTS[variant]
        conv = FreqTimeConv if conv_kind == "ftc" else StdConv
        self.variant = variant
        self.stem = nn.Sequential(conv(3, 64, 7, 2, act=True), nn.MaxPool2d(3, 2, 1))
        chans = [64, 128, 256, 512]
        layers, cin = [], 64
        for i, c in enumerate(chans):
            s = 1 if i == 0 else 2
            layers.append(nn.Sequential(ResBlock(cin, c, s, conv, se[i]), ResBlock(c, c, 1, conv, se[i])))
            cin = c
        self.layer1, self.layer2, self.layer3, self.layer4 = layers
        self.lateral = nn.ModuleList([nn.Conv2d(c, fpn_dim, 1, bias=False) for c in chans])   # Eq. (9)
        self.ppm = PPM(fpn_dim) if use_ppm else nn.Identity()
        self.smooth = nn.ModuleList([nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False) for _ in chans])  # Eq. (11)
        self.fuse = AFF(4 * fpn_dim, 512) if use_aff else StaticFusion(4 * fpn_dim, 512)
        self.head = Head(512, n_classes, dropout)

    def pyramid(self, x):
        c1 = self.layer1(self.stem(x))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        l1, l2, l3, l4 = [lat(c) for lat, c in zip(self.lateral, (c1, c2, c3, c4))]
        p5 = self.ppm(l4)                                                       # P5 = PPM(L4)
        p4 = l3 + F.interpolate(p5, size=l3.shape[-2:], mode="nearest")         # Eq. (10)
        p3 = l2 + F.interpolate(p4, size=l2.shape[-2:], mode="nearest")
        p2 = l1 + F.interpolate(p3, size=l1.shape[-2:], mode="nearest")
        ps = [sm(p) for sm, p in zip(self.smooth, (p2, p3, p4, p5))]
        size = ps[0].shape[-2:]
        up = [ps[0]] + [F.interpolate(p, size=size, mode="bilinear", align_corners=False) for p in ps[1:]]
        return torch.cat(up, 1), c4                                            # Eq. (15)

    def forward(self, x):
        xcat, _ = self.pyramid(x)
        return self.head(self.fuse(xcat))


# ------------------------------------------------------------------ baselines (Table 12, "Ours" rows)
def _timm(name, pretrained, **kw):
    import timm
    try:
        return timm.create_model(name, pretrained=pretrained, **kw)
    except Exception as e:  # no internet -> random init
        print(f"[models] {name}: pretrained weights unavailable ({type(e).__name__}); random init")
        return timm.create_model(name, pretrained=False, **kw)


class CBAM(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(c, c // r, 1), nn.ReLU(inplace=True), nn.Conv2d(c // r, c, 1))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        ca = torch.sigmoid(self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True)))
        x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return x * sa


class EffNetAttention(nn.Module):
    """EfficientNet-B0 with a CBAM attention block before pooling."""

    def __init__(self, n_classes, dropout=0.3, pretrained=True, res=128):
        super().__init__()
        self.body = _timm("efficientnet_b0", pretrained, num_classes=0, global_pool="")
        c = self.body.num_features
        self.att = CBAM(c)
        self.head = Head(c, n_classes, dropout)

    def forward(self, x):
        return self.head(self.att(self.body(x)))


class EnhancedViT(nn.Module):
    """ViT-Small/16 (ImageNet) at the training resolution, mean + CLS token pooling."""

    def __init__(self, n_classes, dropout=0.3, pretrained=True, res=128):
        super().__init__()
        self.body = _timm("vit_small_patch16_224", pretrained, num_classes=0, img_size=res, global_pool="")
        c = self.body.num_features
        self.head = Head(2 * c, n_classes, dropout)

    def forward(self, x):
        t = self.body.forward_features(x)
        return self.head(torch.cat([t[:, 0], t[:, 1:].mean(1)], 1))


class HybridCNNTransformer(nn.Module):
    """ResNet-18 stages 1-3 (ImageNet) -> 2-layer Transformer encoder over the H/16 x W/16 tokens."""

    def __init__(self, n_classes, dropout=0.3, pretrained=True, res=128, dim=256, depth=2, heads=4):
        super().__init__()
        self.cnn = _timm("resnet18", pretrained, features_only=True, out_indices=(3,))
        c = self.cnn.feature_info.channels()[-1]
        self.proj = nn.Conv2d(c, dim, 1)
        n_tok = (res // 16) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n_tok, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = Head(dim, n_classes, dropout)

    def forward(self, x):
        t = self.proj(self.cnn(x)[-1]).flatten(2).transpose(1, 2)
        if t.shape[1] != self.pos.shape[1]:
            raise ValueError("HybridCNNTransformer: input resolution differs from the one it was built for")
        t = self.norm(self.encoder(t + self.pos))
        return self.head(t.mean(1))


class ResNet18(nn.Module):
    def __init__(self, n_classes, dropout=0.3, pretrained=True, res=128):
        super().__init__()
        self.body = _timm("resnet18", pretrained, num_classes=0, global_pool="")
        self.head = Head(self.body.num_features, n_classes, dropout)

    def forward(self, x):
        return self.head(self.body(x))


BASELINES = {"effnet_att": EffNetAttention, "vit": EnhancedViT, "hybrid": HybridCNNTransformer, "resnet18": ResNet18}
PRETRAINED_MODELS = set(BASELINES)


def build_model(name, n_classes, cfg, res=None):
    res = res or cfg["res"]
    if name in VARIANTS:
        return FreqAFFNet(n_classes, name, cfg["dropout"])
    if name in BASELINES:
        return BASELINES[name](n_classes, cfg["dropout"], cfg.get("pretrained_baselines", True), res)
    raise KeyError(name)


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def param_table(model):
    """Parameters per block, laid out like Table 3."""
    rows = [("FreqTimeConv / stem", model.stem), ("Layer1", model.layer1), ("Layer2", model.layer2),
            ("Layer3", model.layer3), ("Layer4", model.layer4), ("FPN lateral", model.lateral),
            ("PPM", model.ppm), ("FPN smooth", model.smooth), ("AFF / fusion", model.fuse),
            ("FC + BN", model.head.fc)]
    out = [(n, sum(p.numel() for p in m.parameters())) for n, m in rows]
    out.append(("CNN total (excl. training classifier)", sum(v for _, v in out)))
    out.append(("Training classifier (Linear 512->C)", sum(p.numel() for p in model.head.cls.parameters())))
    return out
