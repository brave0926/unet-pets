import random

import numpy as np
import torch
from PIL import Image
from torchvision import datasets
from torchvision.transforms import functional as TF

# ImageNet mean / std (Oxford-IIIT Pet photos are ImageNet-like natural images)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASSES = ["pet", "background", "border"]     # trimap values 1, 2, 3 -> 0, 1, 2


class PetSegmentation(torch.utils.data.Dataset):
    """Oxford-IIIT Pet with trimap masks. Image and mask get the SAME resize / flip."""

    def __init__(self, root="./data", split="trainval", size=128, train=False):
        self.ds = datasets.OxfordIIITPet(root, split=split, target_types="segmentation", download=True)
        self.size = size
        self.train = train

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, mask = self.ds[i]                                                 # PIL image, PIL mask (1, 2, 3)
        img = img.convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.NEAREST)            # NEAREST: no mixed class values
        if self.train and random.random() < 0.5:                               # same flip for image and mask
            img, mask = TF.hflip(img), TF.hflip(mask)
        x = TF.normalize(TF.to_tensor(img), MEAN, STD)                         # [3, size, size]
        y = torch.as_tensor(np.array(mask), dtype=torch.long) - 1              # [size, size], values 0, 1, 2
        return x, y


def get_loaders(batch_size=32, size=128, num_workers=8, root="./data"):
    train = PetSegmentation(root, "trainval", size, train=True)
    test = PetSegmentation(root, "test", size, train=False)
    train_loader = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True,
                                               num_workers=num_workers, pin_memory=True, drop_last=True)
    test_loader = torch.utils.data.DataLoader(test, batch_size=64, shuffle=False,
                                              num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


if __name__ == "__main__":
    train_loader, test_loader = get_loaders(batch_size=8, num_workers=0)
    x, y = next(iter(train_loader))
    print("train images:", len(train_loader.dataset), "| test images:", len(test_loader.dataset))
    print("image batch:", tuple(x.shape), "| mask batch:", tuple(y.shape), y.dtype)
    print("mask values:", sorted(torch.unique(y).tolist()), "->", CLASSES)
    counts = torch.bincount(y.flatten(), minlength=3).float()
    print("pixel share in this batch:", {c: f"{100 * v / counts.sum():.1f}%" for c, v in zip(CLASSES, counts)})
