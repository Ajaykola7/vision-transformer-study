"""Train one model of the study.

    python3 train.py --run vit-strong

Runs: resnet-basic, resnet-strong, vit-basic, vit-strong, vit-no-position, vit-conv-stem, vit-patch-16, and three
that see a quarter of the images for the same number of steps: resnet-quarter (basic), vit-quarter (strong) and
vit-quarter-basic.
"basic" is a random shift and mirror; "strong" adds mixup or cutmix, label smoothing and, for the ViT, stochastic depth.
The accuracy reported is that of the last step on the 10,000 validation images; nothing is selected on them.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import torch
from torch.nn import functional as F

from vit import data, models

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent / "datasets/tiny-imagenet/tiny-imagenet-200"
VIT = {"drop_path": 0.1}
RUNS = {
    "resnet-basic": ("resnet", {}, False, 1.0),
    "resnet-strong": ("resnet", {}, True, 1.0),
    "vit-basic": ("vit", {}, False, 1.0),
    "vit-strong": ("vit", VIT, True, 1.0),
    "vit-no-position": ("vit", {**VIT, "position": "none"}, True, 1.0),
    "vit-conv-stem": ("vit", {**VIT, "stem": "conv"}, True, 1.0),
    "vit-patch-16": ("vit", {**VIT, "patch": 16}, True, 1.0),
    "resnet-quarter": ("resnet", {}, False, 0.25),
    "vit-quarter": ("vit", VIT, True, 0.25),
    "vit-quarter-basic": ("vit", {}, False, 0.25),
}


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def accuracy(model, images, labels, device, change=None, batch=500):
    """(top-1, top-5) on uint8 images; change(x) can alter the normalised batch first."""
    model.eval()
    first = five = 0
    for start in range(0, len(images), batch):
        x = data.normalise(images[start:start + batch].to(device))
        best = model(x if change is None else change(x)).topk(5, 1).indices.cpu()
        y = labels[start:start + batch, None]
        first += (best[:, :1] == y).sum().item()
        five += (best == y).any(1).sum().item()
    return first / len(images), five / len(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=RUNS, required=True)
    parser.add_argument("--data", type=pathlib.Path, default=DATA)
    parser.add_argument("--epochs", type=int, default=15, help="passes over the full training set (a quarter run does as many steps)")
    parser.add_argument("--batch", type=int, default=256)
    arguments = parser.parse_args()
    family, settings, strong, share = RUNS[arguments.run]
    device = pick_device()
    images, labels = (torch.from_numpy(x) for x in data.load(arguments.data, "train"))
    val_images, val_labels = (torch.from_numpy(x) for x in data.load(arguments.data, "val"))
    steps = arguments.epochs * len(images) // arguments.batch
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    if share < 1:                                                               # the same share of every class
        keep = torch.cat([torch.nonzero(labels == c)[:, 0][:int(share * (labels == c).sum())] for c in range(200)])
        images, labels = images[keep], labels[keep]
    images, labels = images.to(device), labels.to(device)
    model = models.build(family, **settings).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    plain = [p for p in model.parameters() if p.dim() < 2]
    optimiser = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": plain, "weight_decay": 0.0}], 1e-3)
    warmup = steps // 15
    history, running, begin = [], None, time.time()
    order = torch.randperm(len(images), generator=generator)
    for step in range(steps):
        rate = 1e-3 * ((step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup))))
        for group in optimiser.param_groups:
            group["lr"] = rate
        at = (step * arguments.batch) % len(images)
        if at + arguments.batch > len(images):
            order, at = torch.randperm(len(images), generator=generator), 0
        pick = order[at:at + arguments.batch].to(device)
        x, y = data.crop_and_flip(data.normalise(images[pick]), generator), labels[pick]
        model.train()
        if strong:
            x, target = data.mix(x, y, 200, generator)
            loss = -(target * F.log_softmax(model(x), 1)).sum(1).mean()
        else:
            loss = F.cross_entropy(model(x), y)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        running = loss.item() if running is None else 0.99 * running + 0.01 * loss.item()
        if (step + 1) % max(1, steps // 15) == 0 or step + 1 == steps:
            if not math.isfinite(running):
                raise RuntimeError(f"the loss is not finite at step {step + 1}")
            top1, top5 = accuracy(model, val_images, val_labels, device)
            history.append({"step": step + 1, "loss": running, "top1": top1, "top5": top5, "minutes": (time.time() - begin) / 60})
            print(f"{step + 1:6d} of {steps}  loss {running:.3f}  validation {100 * top1:.1f}% (top five {100 * top5:.1f}%)  {history[-1]['minutes']:.1f} min", flush=True)
    seen = accuracy(model, images[:10000].cpu(), labels[:10000].cpu(), device)[0]
    for folder in ("weights", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    models.save(model, ROOT / f"weights/{arguments.run}.pt", family, run=arguments.run)
    (ROOT / f"results/training_{arguments.run}.json").write_text(json.dumps({"parameters": sum(p.numel() for p in model.parameters()), "training_images": len(images),
                                                                              "accuracy_on_training_images": seen, "history": history}, indent=1) + "\n")


if __name__ == "__main__":
    main()
