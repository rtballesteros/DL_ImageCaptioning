"""
Cache ResNet-101 (ImageNet) region features for every image, so decoder-only runs
skip the encoder.

Output: data/processed/features/{split}_features.npy, float16, shape [N_images, 196, 2048],
rows in the same order as image_names in {split}.pt.

Grid size: ResNet-101's last block (layer4) downsamples by 32, so a 448x448 input
gives a true 14x14 grid. A 224x224 input would give only 7x7. Agree on image_size with
the model side; it must match what the encoder uses when fine-tuning.

Usage:
  python src/cache_features.py --image_dir data/flickr8k/Images
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dataset import get_transform


class ImageOnly(Dataset):
    def __init__(self, names, image_dir, tf):
        self.names, self.dir, self.tf = names, Path(image_dir), tf

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return self.tf(Image.open(self.dir / self.names[i]).convert("RGB"))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir", required=True)
    p.add_argument("--processed_dir", default="data/processed")
    p.add_argument("--image_size", type=int, default=448)
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    resnet = torchvision.models.resnet101(weights="IMAGENET1K_V2")
    encoder = torch.nn.Sequential(*list(resnet.children())[:-2]).to(dev).eval()

    out_dir = Path(args.processed_dir) / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        names = torch.load(Path(args.processed_dir) / f"{split}.pt")["image_names"]
        tf = get_transform(split, args.image_size, augment=False)  # no augmentation in the cache
        dl = DataLoader(ImageOnly(names, args.image_dir, tf), batch_size=args.batch_size,
                        num_workers=4)
        feats = []
        for x in dl:
            f = encoder(x.to(dev))                    # [B, 2048, h, w]
            f = f.flatten(2).transpose(1, 2)          # [B, h*w, 2048]
            feats.append(f.half().cpu().numpy())
        feats = np.concatenate(feats)
        np.save(out_dir / f"{split}_features.npy", feats)
        print(split, feats.shape, f"{feats.nbytes / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
