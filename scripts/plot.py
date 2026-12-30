"""The figure in the README, from results/evaluation.json and the training records.

    python3 scripts/plot.py        (after evaluate.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
NAMES = {"resnet-basic": "ResNet, basic augmentation", "resnet-strong": "ResNet, strong augmentation", "vit-basic": "ViT, basic augmentation",
         "vit-strong": "ViT, strong augmentation", "vit-no-position": "ViT without positions", "vit-conv-stem": "ViT, convolution stem",
         "vit-patch-16": "ViT, 16-pixel patches", "resnet-quarter": "ResNet, basic, a quarter of the images",
         "vit-quarter-basic": "ViT, basic, a quarter of the images", "vit-quarter": "ViT, strong, a quarter of the images"}
COLOURS = {"resnet-basic": "#d93025", "resnet-strong": "#f28b82", "vit-basic": "#8ab4f8", "vit-strong": "#1a73e8", "vit-no-position": "#9aa0a6",
           "vit-conv-stem": "#188038", "vit-patch-16": "#f29900", "resnet-quarter": "#d93025", "vit-quarter-basic": "#8ab4f8", "vit-quarter": "#1a73e8"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    results = json.loads((arguments.results / "evaluation.json").read_text())
    figure, ((bars, curves, shuffle), (drop, distance, position)) = plt.subplots(2, 3, figsize=(16.5, 9.6))
    runs = [r for r in NAMES if r in results]
    bars.barh(range(len(runs)), [100 * results[r]["top1"] for r in runs], color=[COLOURS[r] for r in runs],
              hatch=[("//" if "quarter" in r else "") for r in runs], edgecolor="white")
    for i, r in enumerate(runs):
        bars.text(100 * results[r]["top1"] + 0.4, i, f"{100 * results[r]['top1']:.1f}%   (training images: {100 * results[r]['accuracy_on_training_images']:.0f}%)", va="center", fontsize=8.5)
    bars.set_yticks(range(len(runs)))
    bars.set_yticklabels([NAMES[r] for r in runs], fontsize=9)
    bars.invert_yaxis()
    bars.set_xlim(0, 100 * max(results[r]["top1"] for r in runs) * 1.75)
    bars.set_xlabel("validation accuracy (%)")
    bars.set_title("Accuracy on 10,000 validation images")
    for r in ("resnet-basic", "resnet-strong", "vit-basic", "vit-strong"):
        path = arguments.results / f"training_{r}.json"
        if path.exists():
            history = json.loads(path.read_text())["history"]
            curves.plot([h["step"] for h in history], [100 * h["top1"] for h in history], "o-", ms=3, lw=1.8, color=COLOURS[r], label=NAMES[r])
    curves.set_xlabel("training step")
    curves.set_ylabel("validation accuracy (%)")
    curves.set_title("During training")
    curves.legend(frameon=False, fontsize=9)
    compared = [r for r in ("resnet-strong", "vit-strong", "vit-conv-stem", "vit-patch-16", "vit-no-position") if r in results]
    for r in compared:
        row = results[r]
        shuffle.plot(range(4), [100 * row["top1"]] + [100 * row["shuffled"][g] for g in ("2", "4", "8")], "o-", lw=2, ms=5, color=COLOURS[r], label=NAMES[r])
        drop.plot([0, 25, 50, 75], [100 * row["top1"]] + [100 * row["dropped"][s] for s in ("0.25", "0.5", "0.75")], "o-", lw=2, ms=5, color=COLOURS[r], label=NAMES[r])
    shuffle.set_xticks(range(4))
    shuffle.set_xticklabels(["in order", "2 x 2 tiles\nshuffled", "4 x 4", "8 x 8"])
    shuffle.set_ylabel("validation accuracy (%)")
    shuffle.set_title("When the picture is cut up and shuffled")
    shuffle.legend(frameon=False, fontsize=9)
    drop.set_xlabel("share of 8 x 8 tiles greyed out (%)")
    drop.set_ylabel("validation accuracy (%)")
    drop.set_title("When parts of the picture are hidden")
    drop.legend(frameon=False, fontsize=9)
    for r, marker in (("vit-strong", "o"), ("vit-conv-stem", "s"), ("vit-basic", "^")):
        if r in results and "attention_distance" in results[r]:
            found = np.array(results[r]["attention_distance"])                   # (layers, heads)
            layers = np.arange(1, len(found) + 1)
            distance.plot(np.repeat(layers, found.shape[1]), found.ravel(), marker, ms=4, color=COLOURS[r], alpha=0.35, ls="")
            distance.plot(layers, found.mean(1), "-", lw=2, color=COLOURS[r], label=NAMES[r])
            distance.axhline(results[r]["uniform_attention_distance"], color="#5f6368", lw=0.8, ls="--")
    distance.text(0.01, results.get("vit-strong", results[runs[0]]).get("uniform_attention_distance", 0), " looking everywhere equally", ha="left", va="bottom",
                  fontsize=8.5, color="#5f6368", transform=distance.get_yaxis_transform())
    distance.set_xlabel("layer")
    distance.set_ylabel("mean distance a head looks (pixels)")
    distance.set_title("How far each attention head looks (dots: heads)")
    distance.legend(frameon=False, fontsize=9)
    if "vit-strong" in results and "position_similarity" in results["vit-strong"]:
        similar = np.array(results["vit-strong"]["position_similarity"])
        grid = int(round(len(similar) ** 0.5))
        tiles = similar.reshape(grid, grid, grid, grid).transpose(0, 2, 1, 3).reshape(grid * grid, grid * grid)
        shown = position.imshow(tiles, cmap="RdBu_r", vmin=-1, vmax=1)
        for k in range(1, grid):
            position.axhline(k * grid - 0.5, color="white", lw=1.5)
            position.axvline(k * grid - 0.5, color="white", lw=1.5)
        position.set_xticks([])
        position.set_yticks([])
        position.set_title("Learned positions: each tile shows how alike one patch's\nposition code is to every other patch's")
        figure.colorbar(shown, ax=position, fraction=0.046, pad=0.04)
    else:
        position.axis("off")
    for axis in (bars, curves, shuffle, drop, distance):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
