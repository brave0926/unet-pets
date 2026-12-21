# Analysis: U-Net with vs. without skip connections

Setup: same U-Net (7,763,107 parameters in both runs), Oxford-IIIT Pet trimaps (pet / background / border),
128×128, 50 epochs, Adam lr 1e-3 + cosine, batch 32, AMP bf16, seed 0, one RTX 4090.
"Without skips" = every skip tensor replaced by zeros, so the architecture and parameter count stay identical.
Rule: a difference of ≤ ~1%p counts as no difference.

## Results (test set, 3,669 images)

| Model | mIoU | IoU pet | IoU background | IoU border | Pixel acc | Final train loss | Final test loss |
|---|---|---|---|---|---|---|---|
| U-Net (with skips) | **76.31%** | 84.22% | 91.41% | **53.29%** | 91.28% | 0.121 | **0.281** |
| U-Net without skips | 72.23% | 81.20% | 89.90% | 45.58% | 89.45% | **0.103** | 0.349 |
| Difference | **+4.08%p** | +3.02%p | +1.51%p | **+7.71%p** | +1.83%p | | |

Figures: `results/curves.png` (loss and IoU per epoch), `results/masks.png` (6 test images).

## Prediction vs. result

| | Prediction | Result | Verdict |
|---|---|---|---|
| Q1 | With skips has higher mIoU, by more than 5%p | +4.08%p | **Partly right**: clearly better (far above 1%p), but the gap is smaller than predicted |
| Q2 | The biggest drop without skips is the border class | border −7.71, pet −3.02, background −1.51 | **Right**, including the order |
| Q3 | Without skips the masks are blobby, with skips sharp | No-skip masks are smooth rounded shapes; legs, paws and ear tips are lost. With skips the masks follow the real outline | **Right** |
| Q4 | Without skips the train loss is also higher (it cannot fit the detail) | Higher only early (epoch 10: 0.312 vs 0.274). At epoch 50 it is **lower** (0.103 vs 0.121), while its test loss **rises** from 0.301 (epoch 25) to 0.349 | **Wrong**: the problem is generalisation, not fitting |

## Interpretation

**1. Skips carry the "where exactly".** The bottleneck is only 8×8 for a 128×128 image, so one cell covers
16×16 pixels. It knows *what* is in the image and *roughly where*, but not the exact outline. With skips, the
decoder receives the encoder's full-resolution features at every level (128, 64, 32, 16) and can place
the edge precisely. This is why the **border** (a thin outline) suffers most (−7.7%p) and the large,
easy **background** suffers least (−1.5%p).

**2. Why the gap is smaller than predicted.** Pets are large objects that fill much of the image. A
coarse 8×8 map plus learned upsampling (ConvTranspose) already recovers the overall shape well, so pet and
background IoU drop only a little. The gap appears almost only at the edges, and edges are a small share of the
pixels. On tasks with thin or small structures (cells, roads, the original EM task of the paper), the gap
should be bigger.

**3. Q4: no skips = memorising shapes.** Without skips, the decoder must rebuild every outline from the
compressed 8×8 code. Over 50 epochs it learns to reproduce the *training* masks (lower train loss), but those
memorised shapes do not transfer to new pets, so test loss goes up after epoch ~25 (overfitting, as with
ViT in Stage 2). With skips, the decoder uses local image evidence (edges, colour changes) that works on any
image, so its test loss stays flat at about 0.27–0.28.

**4. The result is consistent, not luck.** The mIoU gap appears in the first epochs (epoch 1: 55.2 vs
43.3%, epoch 10: 70.8 vs 66.6%) and stays at about 4%p until the end. With skips also wins on **all 6**
images in `masks.png` (average 81.1 vs 77.1%).

**5. Failure case.** Test image 1722 (white-and-black dog on a white background) is the hardest for
both models (59.8 vs 51.6%). With skips, the left edge becomes jagged because the white fur and background look
the same at the pixel level. Without skips, the model draws a smooth blob and misses the left side.
Skips give detail, but they cannot fix missing contrast.

## Limitations
- One seed per setting (course rule); the 4%p gap is large compared with the 1%p threshold and consistent over
  epochs and images, but seed variance was not measured.
- Small resolution (128×128) and base 32 channels; the original U-Net uses 572×572 inputs and 64 channels.
- No early stopping: the no-skip model's test score could be slightly higher at its best epoch.