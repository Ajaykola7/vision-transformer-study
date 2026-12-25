"""The two families: a Vision Transformer (Dosovitskiy et al., 2021) and a ResNet (He et al., 2016), both about 3.6M
parameters for 64 x 64 images."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads, drop_path):
        super().__init__()
        self.heads, self.drop_path = heads, drop_path
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def skip(self, branch):
        """Stochastic depth (Huang et al., 2016): in training, drop this branch for a random share of the images."""
        if not self.training or self.drop_path == 0:
            return branch
        keep = (torch.rand(len(branch), 1, 1, device=branch.device) >= self.drop_path).to(branch.dtype)
        return branch * keep / (1 - self.drop_path)

    def attention(self, x, weights=False):
        n, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if weights:                                                              # (n, heads, t, t): who looks at whom
            return ((q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)).softmax(-1)
        return self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d))

    def forward(self, x):
        x = x + self.skip(self.attention(x))
        return x + self.skip(self.mlp(self.norm2(x)))


def sincos(grid, width):
    """Fixed 2-D position codes: sines and cosines of the row and of the column at geometrically spaced frequencies."""
    frequency = 1.0 / 10000 ** (torch.arange(width // 4) / (width // 4))
    y, x = torch.meshgrid(torch.arange(grid).float(), torch.arange(grid).float(), indexing="ij")
    parts = [f(v.reshape(-1, 1) * frequency) for v in (y, x) for f in (torch.sin, torch.cos)]
    return torch.cat(parts, 1)


class ViT(nn.Module):
    """position: "learned", "sincos" or "none"; stem: "patch" (one linear map of each patch) or "conv" (three small
    stride-2 convolutions, Xiao et al., 2021). Tokens are averaged at the end; there is no class token."""

    def __init__(self, classes=200, image=64, patch=8, width=192, depth=8, heads=3, position="learned", stem="patch", drop_path=0.0):
        super().__init__()
        self.settings = dict(classes=classes, image=image, patch=patch, width=width, depth=depth, heads=heads, position=position, stem=stem, drop_path=drop_path)
        self.grid = image // patch
        if stem == "patch":
            self.stem = nn.Conv2d(3, width, patch, patch)
        else:
            sizes, layers, strides = [3, width // 4, width // 2, width], [], int(math.log2(patch))
            for i in range(strides):
                layers += [nn.Conv2d(sizes[min(i, 2)], sizes[min(i + 1, 3)], 3, 2, 1, bias=False), nn.BatchNorm2d(sizes[min(i + 1, 3)]), nn.ReLU()]
            self.stem = nn.Sequential(*layers, nn.Conv2d(sizes[min(strides, 3)], width, 1))
        if position == "learned":
            self.position = nn.Parameter(torch.randn(self.grid ** 2, width) * 0.02)
        elif position == "sincos":
            self.register_buffer("position", sincos(self.grid, width))
        else:
            self.position = None
        self.blocks = nn.ModuleList(Block(width, heads, drop_path * i / max(1, depth - 1)) for i in range(depth))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, classes)

    def tokens(self, x):
        x = self.stem(x).flatten(2).transpose(1, 2)
        return x if self.position is None else x + self.position

    def forward(self, x):
        x = self.tokens(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(1))

    @torch.no_grad()
    def attention_maps(self, x):
        """Attention weights of every layer: (layers, n, heads, tokens, tokens)."""
        x, out = self.tokens(x), []
        for block in self.blocks:
            out.append(block.attention(x, weights=True))
            x = block(x)
        return torch.stack(out)


class Residual(nn.Module):
    def __init__(self, inside, outside, stride):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(inside, outside, 3, stride, 1, bias=False), nn.BatchNorm2d(outside), nn.ReLU(),
                                  nn.Conv2d(outside, outside, 3, 1, 1, bias=False), nn.BatchNorm2d(outside))
        self.skip = None if stride == 1 and inside == outside else nn.Sequential(nn.Conv2d(inside, outside, 1, stride, bias=False), nn.BatchNorm2d(outside))

    def forward(self, x):
        return F.relu(self.body(x) + (x if self.skip is None else self.skip(x)))


class ResNet(nn.Module):
    def __init__(self, classes=200, widths=(48, 96, 192, 352), blocks=(2, 2, 2, 1)):
        super().__init__()
        self.settings = dict(classes=classes, widths=tuple(widths), blocks=tuple(blocks))
        layers, inside = [nn.Conv2d(3, widths[0], 3, 2, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU()], widths[0]      # 64 to 32 pixels
        for stage, (width, count) in enumerate(zip(widths, blocks)):
            for i in range(count):
                layers.append(Residual(inside, width, 2 if i == 0 and stage > 0 else 1))
                inside = width
        self.layers, self.head = nn.Sequential(*layers), nn.Linear(inside, classes)

    def forward(self, x):
        return self.head(self.layers(x).mean((2, 3)))


def build(family, **settings):
    return (ViT if family == "vit" else ResNet)(**settings)


def save(model, path, family, **extra):
    torch.save({"family": family, "settings": model.settings, "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **extra}, path)


def load(path, device="cpu"):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = build(stored["family"], **stored["settings"])
    model.load_state_dict(stored["state"])
    return model.to(device).eval(), stored
