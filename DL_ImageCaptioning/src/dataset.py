"""
Datasets and dataloaders for Caption Crusaders (Flickr8k).

Two modes:
  mode="image"    -> returns image tensors [3, H, W]; use when fine-tuning the encoder.
  mode="features" -> returns cached ResNet-101 features [196, 2048]; use for fast
                     decoder-only training (run src/cache_features.py first).

Batch formats (what the model code receives):
  train:    (x, captions [B, max_len+2], lengths [B])
  val/test: (x, captions [B, max_len+2], lengths [B], references)
            references: list of B lists, each with the 5 tokenized reference captions.
            Val/test yield ONE item per image (with its first caption) so BLEU is
            computed once per image against all five references.

For the no-attention baseline, use features.mean(dim=1) -> [B, 2048].
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transform(split, image_size=448, augment=True):
    ops = [transforms.Resize((image_size, image_size))]
    if split == "train" and augment:
        # No horizontal flip: it would make captions mentioning "left"/"right" wrong.
        ops.append(transforms.ColorJitter(0.2, 0.2, 0.2))
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


class Vocab:
    def __init__(self, path):
        self.itos = json.load(open(path))["itos"]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad, self.start, self.end, self.unk = (self.stoi[t] for t in
                                                    ("<pad>", "<start>", "<end>", "<unk>"))

    def __len__(self):
        return len(self.itos)

    def decode(self, ids):
        words = []
        for i in (ids.tolist() if torch.is_tensor(ids) else ids):
            if i == self.end:
                break
            if i not in (self.pad, self.start):
                words.append(self.itos[i])
        return words


class Flickr8kCaptions(Dataset):
    def __init__(self, split, processed_dir="data/processed", image_dir=None,
                 mode="features", features_dir=None, image_size=448, augment=True):
        assert mode in ("image", "features")
        self.split, self.mode = split, mode
        d = torch.load(Path(processed_dir) / f"{split}.pt")
        self.image_names = d["image_names"]
        self.img_index = {n: i for i, n in enumerate(self.image_names)}
        self.per_image = split != "train"

        if self.per_image:  # one item per image: keep its first caption, all 5 refs
            first = {}
            for k, n in enumerate(d["pair_images"]):
                first.setdefault(n, k)
            keep = [first[n] for n in self.image_names]
            self.items = list(self.image_names)
            self.captions, self.lengths = d["captions"][keep], d["lengths"][keep]
            self.references = d["references"]
        else:
            self.items = d["pair_images"]
            self.captions, self.lengths = d["captions"], d["lengths"]

        if mode == "image":
            assert image_dir, "image_dir is required in image mode"
            self.image_dir = Path(image_dir)
            self.transform = get_transform(split, image_size, augment)
        else:
            fdir = Path(features_dir or Path(processed_dir) / "features")
            self.features = np.load(fdir / f"{split}_features.npy", mmap_mode="r")
            assert len(self.features) == len(self.image_names), "feature cache out of date"

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name = self.items[i]
        if self.mode == "image":
            x = self.transform(Image.open(self.image_dir / name).convert("RGB"))
        else:
            x = torch.from_numpy(np.array(self.features[self.img_index[name]], dtype=np.float32))
        out = (x, self.captions[i], self.lengths[i])
        if self.per_image:
            out += (self.references[i],)
        return out


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    caps = torch.stack([b[1] for b in batch])
    lens = torch.stack([b[2] for b in batch])
    if len(batch[0]) == 4:
        return xs, caps, lens, [b[3] for b in batch]
    return xs, caps, lens


def get_dataloaders(batch_size=64, processed_dir="data/processed", mode="features",
                    image_dir=None, features_dir=None, image_size=448, augment=True,
                    num_workers=4, seed=42):
    g = torch.Generator().manual_seed(seed)
    loaders = []
    for split in ("train", "val", "test"):
        ds = Flickr8kCaptions(split, processed_dir, image_dir, mode, features_dir,
                              image_size, augment)
        loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                                  collate_fn=collate, num_workers=num_workers,
                                  pin_memory=torch.cuda.is_available(), generator=g))
    return tuple(loaders)
