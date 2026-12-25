"""Accuracy of every trained model, how each copes with scrambled and missing patches, and where the ViT looks.

    python3 evaluate.py

Writes results/evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from train import DATA, RUNS, accuracy, pick_device
from vit import data, models

ROOT = pathlib.Path(__file__).resolve().parent


def attention_distance(maps, grid, patch):
    """maps (layers, n, heads, t, t). How far, in pixels, each head looks on average: (layers, heads)."""
    y, x = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    at = torch.stack([y.reshape(-1), x.reshape(-1)], 1).float()
    distance = torch.cdist(at, at) * patch
    return (maps.cpu() * distance).sum(-1).mean((1, 3))


def uniform_distance(grid, patch):
    """What a head that looks everywhere equally would score."""
    return attention_distance(torch.full((1, 1, 1, grid * grid, grid * grid), 1 / grid ** 2), grid, patch).item()


def position_correlations(similarity):
    """How alike two patches' position codes are (a square grid's (n, n) cosine similarities), correlated with the
    distance between the two patches and with the difference in their distances from the centre. Self-pairs left out."""
    similarity = np.asarray(similarity, dtype=float)
    grid = int(round(len(similarity) ** 0.5))
    rows, cols = np.divmod(np.arange(grid * grid), grid)
    centre = (grid - 1) / 2
    from_centre = np.hypot(rows - centre, cols - centre)
    others = ~np.eye(grid * grid, dtype=bool)
    between = np.hypot(rows[:, None] - rows[None], cols[:, None] - cols[None])[others]
    radial = np.abs(from_centre[:, None] - from_centre[None])[others]
    alike = similarity[others]
    return {"distance_between_patches": float(np.corrcoef(alike, between)[0, 1]),
            "difference_in_distance_from_centre": float(np.corrcoef(alike, radial)[0, 1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=DATA)
    arguments = parser.parse_args()
    device = pick_device()
    images, labels = (torch.from_numpy(x) for x in data.load(arguments.data, "val"))
    results = {}
    for run in RUNS:
        path = ROOT / f"weights/{run}.pt"
        if not path.exists():
            continue
        model = models.load(path, device)[0]
        training = json.loads((ROOT / f"results/training_{run}.json").read_text())
        top1, top5 = accuracy(model, images, labels, device)
        row = {"parameters": training["parameters"], "training_images": training["training_images"], "top1": top1, "top5": top5,
               "accuracy_on_training_images": training["accuracy_on_training_images"], "minutes": training["history"][-1]["minutes"]}
        row["shuffled"] = {str(grid): accuracy(model, images, labels, device, lambda x, grid=grid: data.shuffle_patches(x, grid, torch.Generator().manual_seed(0)))[0]
                           for grid in (2, 4, 8)}
        row["dropped"] = {str(share): accuracy(model, images, labels, device, lambda x, share=share: data.drop_patches(x, share, torch.Generator().manual_seed(0)))[0]
                          for share in (0.25, 0.5, 0.75)}
        x = data.normalise(images[:500].to(device))
        with torch.no_grad():
            model(x)
            begin = time.perf_counter()
            for _ in range(5):
                model(x).cpu()
        row["images_per_second"] = 5 * len(x) / (time.perf_counter() - begin)
        if isinstance(model, models.ViT):
            maps = torch.cat([model.attention_maps(data.normalise(images[s:s + 250].to(device))).cpu() for s in range(0, min(1000, len(images)), 250)], 1)
            patch = model.settings["patch"]
            row["attention_distance"] = attention_distance(maps, model.grid, patch).tolist()
            row["uniform_attention_distance"] = uniform_distance(model.grid, patch)
            if model.settings["position"] == "learned":
                p = torch.nn.functional.normalize(model.position.detach().cpu(), dim=1)
                row["position_similarity"] = (p @ p.T).numpy().round(3).tolist()
                row["position_code_follows"] = position_correlations((p @ p.T).numpy())
        results[run] = row
        print(f"{run}: {100 * top1:.1f}% (top five {100 * top5:.1f}%), on training images {100 * row['accuracy_on_training_images']:.1f}%; shuffled "
              + ", ".join(f"{g}x{g}: {100 * v:.1f}%" for g, v in row["shuffled"].items()) + "; dropped " + ", ".join(f"{float(s):.0%}: {100 * v:.1f}%" for s, v in row["dropped"].items())
              + (f"; attention distance by layer {np.round(np.mean(row['attention_distance'], 1), 1).tolist()}" if "attention_distance" in row else ""), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
