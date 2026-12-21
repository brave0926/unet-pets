# Predictions (written before the official runs)

## Setup: same budget
- Dataset: Oxford-IIIT Pet, trimap masks with 3 classes: pet, background, border
  (3,680 trainval images for training, 3,669 test images), resized to 128×128
- Same for both: U-Net with 4 levels (base 32), same parameter count, 50 epochs, batch 32,
  Adam lr 1e-3 + cosine decay, pixel-wise cross-entropy, horizontal flip, seed 0, AMP, one RTX 4090
- **Only change:** skip connections ON vs. OFF. When OFF, each skip is replaced by zeros of the same
  shape, so the layers and the number of parameters stay identical.
- Metric: mIoU on the test set = mean IoU over the 3 classes (also reported per class)

Rule: one seed per model, so a gap of about 1%p or less counts as "no difference".

## Q1. Which model has the higher test mIoU?
**Prediction:** U-Net **with skips**, by more than 5%p.
**Why:** without skips, the decoder only gets information from the 8×8 bottleneck. Fine details lost
by pooling (exact edges and positions) cannot be recovered, so masks become blurry.

## Q2. Which class loses the most without skips?
**Prediction:** the **border** class (largest IoU drop), then pet; background changes least.
**Why:** the border is a thin line around the pet, which is pure fine detail. That is exactly what the
skip connections carry. Background is a large, easy region.

## Q3. How do the masks look?
**Prediction:** with skips, masks follow the pet's outline (ears, legs, tail); without skips, they are
rounder, blob-like shapes.

## Q4. Training behaviour
**Prediction:** both train stably. The model without skips has a **higher training loss** too
(not only test), because without the encoder detail it cannot even fit the training masks as precisely.
**Why:** the missing skips are an information problem, not overfitting.

## Summary
| Question | Prediction |
|---|---|
| Q1 mIoU | with skips higher by > 5%p |
| Q2 Biggest drop | border IoU |
| Q3 Masks | with skips sharp, without skips blobby |
| Q4 Training loss | without skips higher on train too |