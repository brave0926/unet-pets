import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [("unet", "U-Net (with skips)", "tab:blue"),
        ("unet_noskip", "U-Net without skips", "tab:red")]


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows or None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    args = parser.parse_args()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    table = ["| Model | Params | Final mIoU (%) | IoU pet | IoU background | IoU border | Pixel acc (%) | Time (min) |",
             "|-------|--------|----------------|---------|----------------|------------|---------------|------------|"]
    for folder, label, color in RUNS:
        rows = read(os.path.join(args.runs, folder, "log.csv"))
        if not rows:
            print(f"skip {label}: no log.csv")
            continue
        with open(os.path.join(args.runs, folder, "config.json")) as f:
            params = json.load(f)["params"]
        ep = [int(r["epoch"]) for r in rows]
        a1.plot(ep, [float(r["train_loss"]) for r in rows], "--", color=color, label=f"{label}: train")
        a1.plot(ep, [float(r["test_loss"]) for r in rows], color=color, label=f"{label}: test")
        a2.plot(ep, [100 * float(r["miou"]) for r in rows], color=color, label=f"{label}: mIoU")
        a2.plot(ep, [100 * float(r["iou_border"]) for r in rows], ":", color=color, label=f"{label}: border IoU")
        last = rows[-1]
        minutes = sum(float(r["time_s"]) for r in rows) / 60
        table.append(f"| {label} | {params:,} | **{100 * float(last['miou']):.2f}** | {100 * float(last['iou_pet']):.2f} | "
                     f"{100 * float(last['iou_background']):.2f} | {100 * float(last['iou_border']):.2f} | "
                     f"{100 * float(last['pixel_acc']):.2f} | {minutes:.1f} |")

    a1.set_title("Loss (cross-entropy per pixel)"); a1.set_xlabel("epoch"); a1.set_ylabel("loss")
    a1.grid(True, alpha=0.3); a1.legend()
    a2.set_title("Test mIoU and border IoU (3,669 images)"); a2.set_xlabel("epoch"); a2.set_ylabel("IoU (%)")
    a2.set_ylim(0, 100); a2.grid(True, alpha=0.3); a2.legend()
    plt.suptitle("Oxford-IIIT Pet segmentation: U-Net with vs. without skip connections")
    plt.tight_layout()
    png = os.path.join(args.runs, "curves.png")
    plt.savefig(png, dpi=150)

    text = "\n".join(table) + "\n"
    with open(os.path.join(args.runs, "results.md"), "w") as f:
        f.write(text)
    print(text)
    print(f"Saved {png} and {args.runs}/results.md")


if __name__ == "__main__":
    main()
