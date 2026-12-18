import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import CLASSES, get_loaders
from unet import UNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device, use_amp, num_classes=3):
    """Test loss, pixel accuracy and IoU per class, counted over ALL test pixels."""
    model.eval()
    inter = torch.zeros(num_classes, dtype=torch.long)
    union = torch.zeros(num_classes, dtype=torch.long)
    total_loss, correct, n_pix = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            scores = model(x)                                   # [B, 3, H, W]
        scores = scores.float()
        total_loss += F.cross_entropy(scores, y, reduction="sum").item()
        pred = scores.argmax(dim=1)                             # [B, H, W]: class with the highest score
        correct += (pred == y).sum().item()
        n_pix += y.numel()
        for c in range(num_classes):
            p, t = pred == c, y == c
            inter[c] += (p & t).sum().item()
            union[c] += (p | t).sum().item()
    ious = (inter.float() / union.clamp(min=1).float()).tolist()
    return total_loss / n_pix, correct / n_pix, sum(ious) / num_classes, ious


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["unet", "unet_noskip"], required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=str, default="runs")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    out_dir = os.path.join(args.out, args.model)
    os.makedirs(out_dir, exist_ok=True)

    train_loader, test_loader = get_loaders(args.batch_size, args.size, args.workers)
    model = UNet(use_skips=(args.model == "unet")).to(device)    # the ONLY difference between the two runs
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    params = sum(p.numel() for p in model.parameters())

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"device": device, "params": params}, f, indent=2)
    print(f"{args.model} | skips {model.use_skips} | params {params:,} | device {device} | AMP {use_amp} | "
          f"train {len(train_loader.dataset)} / test {len(test_loader.dataset)} images | {args.size}x{args.size}")

    start = time.time()
    with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "lr", "train_loss", "test_loss", "pixel_acc", "miou",
                         "iou_pet", "iou_background", "iou_border", "time_s"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            lr = optimizer.param_groups[0]["lr"]
            total_loss, n = 0.0, 0
            for x, y in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    scores = model(x)                                  # [B, 3, H, W]
                    loss = F.cross_entropy(scores, y)                  # cross-entropy on EVERY pixel
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(y)
                n += len(y)
            scheduler.step()

            test_loss, acc, miou, ious = evaluate(model, test_loader, device, use_amp)
            dt = time.time() - t0
            writer.writerow([epoch, f"{lr:.6f}", f"{total_loss / n:.4f}", f"{test_loss:.4f}", f"{acc:.4f}",
                             f"{miou:.4f}"] + [f"{v:.4f}" for v in ious] + [f"{dt:.1f}"])
            f.flush()
            per_class = " ".join(f"{c} {100 * v:.1f}" for c, v in zip(CLASSES, ious))
            print(f"epoch {epoch:3d}/{args.epochs} | train loss {total_loss / n:.4f} | "
                  f"mIoU {100 * miou:5.2f}% ({per_class}) | pixel acc {100 * acc:5.2f}% | {dt:.0f}s", flush=True)

    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    print(f"Done in {(time.time() - start) / 60:.1f} min. Final test mIoU: {100 * miou:.2f}%  -> {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
