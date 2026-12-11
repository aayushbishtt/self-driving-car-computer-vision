"""Steering models in PyTorch: PilotNet as a control, and three transformer variants.

Every model takes frames as float tensors: RGB, normalised with the ImageNet mean and std,
channels first, at the cache resolution 66x200 (the same pixels PilotNet sees). It returns the
steering angle in radians, shape (B,).

  pilotnet  the CNN from ../train_steering_angle/model.py, rebuilt in PyTorch. It is trained by the
            same script as the transformers, so a difference in score comes from the architecture,
            not from a different optimiser or framework.
  vit       a pretrained Vision Transformer from timm (default DeiT-Tiny, ImageNet) with a linear
            head. Frames are upsampled to img_size so the patch grid is close to the one it was
            pretrained on (128x384 with 16 px patches = 8 x 24 = 192 patches; ImageNet had 196).
  hybrid    PilotNet conv1-3 as a stem (48 x 5 x 22 feature map = 110 tokens), then a small
            transformer encoder with a [CLS] token, in place of PilotNet's dense layers.
  temporal  PilotNet conv1-5 turns each of the last T frames into one vector; a transformer attends
            over those T vectors and predicts the angle of the newest frame.
            Input shape (B, T, 3, 66, 200), oldest frame first.
  vit_temporal  the temporal model with the pretrained ViT as its frame encoder instead of PilotNet's
            convs: pretrained features (what won as "vit") plus motion over time (what won as "temporal").
            Same input shape as temporal.
"""
import torch
import torch.nn.functional as F
from torch import nn

ARCHS = ("pilotnet", "hybrid", "temporal", "vit", "vit_temporal")
TEMPORAL_ARCHS = ("temporal", "vit_temporal")  # input is a window of frames
PRETRAINED_ARCHS = ("vit", "vit_temporal")     # contain a pretrained timm backbone
FRAME_SHAPE = (3, 66, 200)

# (in channels, out channels, kernel, stride) of PilotNet's five conv layers, VALID padding
PILOTNET_CONVS = [(3, 24, 5, 2), (24, 36, 5, 2), (36, 48, 5, 2), (48, 64, 3, 1), (64, 64, 3, 1)]


def pilotnet_convs(n_layers):
    layers = []
    for c_in, c_out, k, s in PILOTNET_CONVS[:n_layers]:
        layers += [nn.Conv2d(c_in, c_out, k, s), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


def output_shape(module, shape=FRAME_SHAPE):
    with torch.no_grad():
        return module(torch.zeros(1, *shape)).shape[1:]


def transformer_encoder(d_model, n_layers, n_heads, dropout):
    """Pre-norm encoder (LayerNorm before attention), which trains stably from scratch."""
    layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)


class PilotNet(nn.Module):
    def __init__(self, dropout=0.2):  # TF version: keep_prob 0.8
        super().__init__()
        self.convs = pilotnet_convs(5)
        dims = [output_shape(self.convs).numel(), 1164, 100, 50, 10]  # 64 x 1 x 18 = 1152 inputs
        fc = []
        for a, b in zip(dims[:-1], dims[1:]):
            fc += [nn.Linear(a, b), nn.ReLU(inplace=True), nn.Dropout(dropout)]
        self.fc = nn.Sequential(nn.Flatten(), *fc, nn.Linear(10, 1))

    def forward(self, x):
        return 2 * torch.atan(self.fc(self.convs(x))).squeeze(-1)


class ViTFeatures(nn.Module):
    """Pretrained timm ViT as a frame encoder: (N, 3, 66, 200) -> (N, num_features)."""

    def __init__(self, backbone="deit_tiny_patch16_224", img_size=(128, 384), pretrained=True):
        super().__init__()
        import timm  # only the ViT models need it

        self.img_size = tuple(img_size)
        # img_size differs from 224x224: timm resizes the pretrained position embeddings to the new grid
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                          img_size=self.img_size, drop_path_rate=0.1)
        self.num_features = self.backbone.num_features

    def forward(self, x):
        return self.backbone(F.interpolate(x, size=self.img_size, mode="bilinear", align_corners=False))


class ViTRegressor(ViTFeatures):
    def __init__(self, backbone="deit_tiny_patch16_224", img_size=(128, 384), pretrained=True, dropout=0.1):
        super().__init__(backbone, img_size, pretrained)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.num_features, 1))

    def forward(self, x):
        return self.head(super().forward(x)).squeeze(-1)


class HybridCNNTransformer(nn.Module):
    def __init__(self, d_model=128, n_layers=4, n_heads=4, dropout=0.1):
        super().__init__()
        self.stem = pilotnet_convs(3)
        c, h, w = output_shape(self.stem)  # 48 x 5 x 22
        self.proj = nn.Linear(c, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, 1 + h * w, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.encoder = transformer_encoder(d_model, n_layers, n_heads, dropout)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        tokens = self.proj(self.stem(x).flatten(2).transpose(1, 2))  # (B, 110, d_model)
        tokens = torch.cat([self.cls.expand(len(tokens), -1, -1), tokens], dim=1) + self.pos
        return self.head(self.encoder(tokens)[:, 0]).squeeze(-1)


class TemporalTransformer(nn.Module):
    def __init__(self, seq_len=8, d_model=128, n_layers=4, n_heads=4, dropout=0.1, frame_encoder=None):
        super().__init__()
        self.seq_len = seq_len
        if frame_encoder is None:  # default: PilotNet conv1-5, trained from scratch
            convs = pilotnet_convs(5)
            frame_encoder = nn.Sequential(convs, nn.Flatten(), nn.Linear(output_shape(convs).numel(), d_model))
        self.frame_encoder = frame_encoder  # any module mapping (N, 3, 66, 200) -> (N, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.encoder = transformer_encoder(d_model, n_layers, n_heads, dropout)
        self.head = nn.Linear(d_model, 1)

    def embed(self, frames):
        """(N, 3, 66, 200) -> (N, d_model). In a live car each frame is embedded once and cached."""
        return self.frame_encoder(frames)

    def predict_from_embeddings(self, emb):
        """(B, T, d_model), oldest first -> angle of the newest frame, (B,)."""
        return self.head(self.encoder(emb + self.pos)[:, -1]).squeeze(-1)

    def forward(self, x):
        b, t = x.shape[:2]
        return self.predict_from_embeddings(self.embed(x.flatten(0, 1)).view(b, t, -1))


def build_model(arch, d_model=128, n_layers=4, n_heads=4, dropout=0.1, seq_len=8,
                backbone="deit_tiny_patch16_224", img_size=(128, 384), pretrained=True):
    if arch == "pilotnet":
        return PilotNet()
    if arch == "vit":
        return ViTRegressor(backbone, img_size, pretrained, dropout)
    if arch == "hybrid":
        return HybridCNNTransformer(d_model, n_layers, n_heads, dropout)
    if arch == "temporal":
        return TemporalTransformer(seq_len, d_model, n_layers, n_heads, dropout)
    if arch == "vit_temporal":
        feats = ViTFeatures(backbone, img_size, pretrained)
        encoder = nn.Sequential(feats, nn.Linear(feats.num_features, d_model))
        return TemporalTransformer(seq_len, d_model, n_layers, n_heads, dropout, frame_encoder=encoder)
    raise ValueError(f"unknown arch {arch!r}, choose from {ARCHS}")
