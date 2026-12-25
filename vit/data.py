"""Tiny ImageNet (100,000 training and 10,000 validation images, 64 x 64, 200 classes) and augmentation on the GPU."""

from __future__ import annotations

import pathlib

import numpy as np
import torch
from PIL import Image

MEAN, STD = (0.480, 0.448, 0.398), (0.277, 0.269, 0.282)


def class_ids(root):
    return sorted(p.name for p in (pathlib.Path(root) / "train").iterdir() if p.is_dir())


def _files(root, split):
    root, ids = pathlib.Path(root), class_ids(root)
    if split == "train":
        return [(p, i) for i, w in enumerate(ids) for p in sorted((root / "train" / w / "images").glob("*.JPEG"))]
    rows = [line.split("\t")[:2] for line in (root / "val/val_annotations.txt").read_text().splitlines() if line.strip()]
    return [(root / "val/images" / name, ids.index(w)) for name, w in rows]


def load(root, split):
    """(images uint8 (n, 64, 64, 3), labels (n,)). Cached next to the data after the first call."""
    cache = pathlib.Path(root) / f"vit_{split}_64.npz"
    if cache.exists():
        stored = np.load(cache)
        return stored["images"], stored["labels"]
    files = _files(root, split)
    images = np.empty((len(files), 64, 64, 3), np.uint8)
    for k, (path, _) in enumerate(files):
        with Image.open(path) as image:
            images[k] = np.asarray(image.convert("RGB"))
    labels = np.array([label for _, label in files], np.int64)
    np.savez(cache, images=images, labels=labels)
    return images, labels


def normalise(images):
    """uint8 (n, 64, 64, 3) on any device to float (n, 3, 64, 64)."""
    x = images.permute(0, 3, 1, 2).float() / 255
    return (x - torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)) / torch.tensor(STD, device=x.device).view(1, 3, 1, 1)


def crop_and_flip(x, generator, pad=4):
    """A random shift of up to `pad` pixels (edges mirrored) and a mirror image half the time."""
    n, _, h, w = x.shape
    padded = torch.nn.functional.pad(x, (pad,) * 4, mode="reflect")
    oy, ox = (torch.randint(0, 2 * pad + 1, (n,), generator=generator).to(x.device) for _ in range(2))
    rows = (oy[:, None] + torch.arange(h, device=x.device))[:, None, :, None].expand(n, 3, h, w)
    flip = (torch.rand(n, generator=generator) < 0.5).to(x.device)
    across = torch.arange(w, device=x.device)
    cols = ox[:, None] + torch.where(flip[:, None], w - 1 - across, across)
    return padded.gather(2, torch.nn.functional.pad(rows, (0, 2 * pad))).gather(3, cols[:, None, None, :].expand(n, 3, h, w))


def mix(x, labels, classes, generator, smoothing=0.1):
    """Mixup (Zhang et al., 2018) or CutMix (Yun et al., 2019), one of the two per batch, with smoothed labels.
    Returns (images, target distributions (n, classes))."""
    n = len(x)
    target = torch.full((n, classes), smoothing / classes, device=x.device)
    target.scatter_(1, labels[:, None], 1 - smoothing + smoothing / classes)
    other = torch.randperm(n, generator=generator).to(x.device)
    if torch.rand((), generator=generator) < 0.5:
        share = float(torch.distributions.Beta(0.2, 0.2).sample())           # mixup: mostly one image, a little of another
        x = share * x + (1 - share) * x[other]
    else:
        share = float(torch.rand((), generator=generator))                     # cutmix: paste a box from another image
        h, w = x.shape[-2:]
        bh, bw = int(h * (1 - share) ** 0.5), int(w * (1 - share) ** 0.5)
        top, left = int(torch.randint(0, h - bh + 1, (), generator=generator)), int(torch.randint(0, w - bw + 1, (), generator=generator))
        x = x.clone()
        x[:, :, top:top + bh, left:left + bw] = x[other][:, :, top:top + bh, left:left + bw]
        share = 1 - bh * bw / (h * w)
    return x, share * target + (1 - share) * target[other]


def shuffle_patches(x, grid, generator):
    """Cut each image into grid x grid tiles and put them back in a random order (the same order for the whole batch)."""
    n, c, h, w = x.shape
    tiles = x.reshape(n, c, grid, h // grid, grid, w // grid).permute(0, 2, 4, 1, 3, 5).reshape(n, grid * grid, c, h // grid, w // grid)
    tiles = tiles[:, torch.randperm(grid * grid, generator=generator).to(x.device)]
    return tiles.reshape(n, grid, grid, c, h // grid, w // grid).permute(0, 3, 1, 4, 2, 5).reshape(n, c, h, w)


def drop_patches(x, share, generator, grid=8):
    """Grey out a random share of each image's grid x grid tiles (0 is the mean colour after normalising)."""
    n, _, h, w = x.shape
    keep = torch.rand(n, grid * grid, generator=generator).argsort(1) >= round(share * grid * grid)
    keep = keep.reshape(n, 1, grid, grid).to(x.device).float()
    return x * torch.nn.functional.interpolate(keep, size=(h, w), mode="nearest")
