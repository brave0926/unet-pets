import argparse
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from data import CLASSES, MEAN, STD, PetSegmentation
from unet import UNet, miou

COLORS = ["orange", "darkblue", "yellow"]            # pet, background, border (same order as CLASSES)
MODELS = [("unet", "With skips"), ("unet_noskip", "Without skips")]


def load_model(folder, device):
    """Rebuild the model described in config.json and load its trained weights."""
    with open(os.path.join(folder, "config.json")) as f:
        config = json.load(f)
    model = UNet(use_skips=(config["model"] == "unet"))          # same rule as train.py
    model.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location=device, weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="results/masks.png")
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Pick fixed test images (same seed -> same images), without augmentation
    test_set = PetSegmentation(split="test", size=128, train=False)
    indices = random.Random(args.seed).sample(range(len(test_set)), args.n)
    samples = [test_set[i] for i in indices]
    x = torch.stack([s[0] for s in samples])                     # [n, 3, 128, 128]
    y = torch.stack([s[1] for s in samples])                     # [n, 128, 128]

    # 2. Predict with both models: the class with the highest score at every pixel
    preds, scores = [], []
    for folder, _ in MODELS:
        model = load_model(os.path.join(args.runs, folder), device)
        pred = model(x.to(device)).argmax(dim=1).cpu()           # [n, 128, 128]
        preds.append(pred)
        scores.append([miou(pred[i:i + 1], y[i:i + 1])[0] for i in range(args.n)])   # mIoU per image

    # 3. Undo the normalization so the photos look natural again
    images = (x * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)).clamp(0, 1)

    # 4. Draw one row per image: Image | Ground truth | With skips | Without skips
    fig, axes = plt.subplots(args.n, 4, figsize=(10, 2.6 * args.n + 1), squeeze=False, layout="constrained")
    mask_style = dict(cmap=ListedColormap(COLORS), vmin=0, vmax=2, interpolation="nearest")
    for i, row in enumerate(axes):
        row[0].imshow(images[i].permute(1, 2, 0).numpy())        # [3, H, W] -> [H, W, 3]
        row[1].imshow(y[i].numpy(), **mask_style)
        row[0].set_title("Image")
        row[1].set_title("Ground truth")
        for ax, (_, label), pred, score in zip(row[2:], MODELS, preds, scores):
            ax.imshow(pred[i].numpy(), **mask_style)
            ax.set_title(f"{label}\nmIoU {100 * score[i]:.1f}%")
        for ax in row:
            ax.axis("off")
    fig.legend(handles=[Patch(facecolor=c, edgecolor="gray", label=name) for c, name in zip(COLORS, CLASSES)],
               loc="outside lower center", ncol=3)
    fig.suptitle("Predicted masks: with vs. without skip connections")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150)

    # 5. Print the per-image mIoU of both models and the average
    print(f"{'test index':>10} | {'with skips':>10} | {'without skips':>13}")
    for i, a, b in zip(indices, *scores):
        print(f"{i:>10} | {100 * a:>9.2f}% | {100 * b:>12.2f}%")
    print(f"{'average':>10} | {100 * sum(scores[0]) / args.n:>9.2f}% | {100 * sum(scores[1]) / args.n:>12.2f}%")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
