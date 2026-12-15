"""
Flickr8k caption preprocessing for Caption Crusaders.

Steps (matching our proposal):
  1. Load captions (Kaggle mirror captions.txt: "image,caption" header, 5 rows per image).
  2. Split images into train / val / test (official Flickr_8k.*Images.txt files if given,
     otherwise a seeded random 6000 / 1000 / rest split).
  3. Lowercase + tokenize (letters only, punctuation stripped).
  4. Build vocabulary from TRAIN captions only, keeping words seen >= min_freq times.
  5. Truncate to max_len words, add <start>/<end>, pad, and save everything.

Usage:
  python src/preprocess.py --captions data/flickr8k/captions.txt \
      --split_dir data/flickr8k/splits --out_dir data/processed
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch

PAD, START, END, UNK = "<pad>", "<start>", "<end>", "<unk>"
SPECIALS = [PAD, START, END, UNK]  # PAD must be index 0


# Words used for the ethics analysis (gendered-word rate in references vs. generated captions).
GENDER_WORDS = {
    "male": {"man", "men", "boy", "boys", "he", "his", "him", "male", "guy", "guys", "gentleman"},
    "female": {"woman", "women", "girl", "girls", "she", "her", "hers", "female", "lady", "ladies"},
}


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def load_captions(path):
    caps = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[0].strip().lower() != "image":  # file without header
            f.seek(0)
            reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            img = row[0].strip().split("#")[0]  # handles "xxx.jpg#0" format too
            caption = ",".join(row[1:]).strip()
            caps[img].append(caption)
    return dict(caps)


def make_splits(images, split_dir, seed):
    if split_dir:
        d = Path(split_dir)
        files = {"train": "Flickr_8k.trainImages.txt",
                 "val": "Flickr_8k.devImages.txt",
                 "test": "Flickr_8k.testImages.txt"}
        splits = {}
        for name, fname in files.items():
            names = [l.strip() for l in open(d / fname) if l.strip()]
            splits[name] = [n for n in names if n in images]
        return splits
    print("WARNING: no split files given; using a seeded random split. "
          "Use the official split files to compare with Show, Attend and Tell.")
    imgs = sorted(images)
    random.Random(seed).shuffle(imgs)
    return {"train": imgs[:6000], "val": imgs[6000:7000], "test": imgs[7000:]}


def build_vocab(train_token_lists, min_freq):
    counts = Counter(w for toks in train_token_lists for w in toks)
    words = sorted(w for w, c in counts.items() if c >= min_freq)
    itos = SPECIALS + words
    return {w: i for i, w in enumerate(itos)}, itos, counts


def encode(tokens, stoi, max_len):
    tokens = tokens[:max_len]
    ids = [stoi[START]] + [stoi.get(w, stoi[UNK]) for w in tokens] + [stoi[END]]
    length = len(ids)  # includes <start> and <end>
    ids += [stoi[PAD]] * (max_len + 2 - length)
    return ids, length


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--captions", required=True)
    p.add_argument("--split_dir", default=None)
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--min_freq", type=int, default=5)
    p.add_argument("--max_len", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    caps = load_captions(args.captions)
    splits = make_splits(set(caps), args.split_dir, args.seed)
    tokens = {img: [tokenize(c) for c in cs] for img, cs in caps.items()}

    train_toks = [t for img in splits["train"] for t in tokens[img]]
    stoi, itos, counts = build_vocab(train_toks, args.min_freq)

    stats = {"vocab_size": len(itos), "min_freq": args.min_freq, "max_len": args.max_len,
             "num_unique_train_words": len(counts)}
    for name, imgs in splits.items():
        images, enc, lens, refs = [], [], [], []
        raw_lens, n_unk, n_tok, truncated = [], 0, 0, 0
        for img in imgs:
            refs.append(tokens[img])  # untruncated references, for BLEU
            for t in tokens[img]:
                ids, L = encode(t, stoi, args.max_len)
                images.append(img)
                enc.append(ids)
                lens.append(L)
                raw_lens.append(len(t))
                truncated += len(t) > args.max_len
                n_unk += sum(1 for w in t[:args.max_len] if w not in stoi)
                n_tok += min(len(t), args.max_len)
        torch.save({
            "image_names": imgs,                       # unique images in this split
            "pair_images": images,                     # one entry per (image, caption) pair
            "captions": torch.tensor(enc, dtype=torch.long),
            "lengths": torch.tensor(lens, dtype=torch.long),
            "references": refs,                        # list[list[list[str]]], aligned with image_names
        }, out / f"{name}.pt")

        all_words = [w for img in imgs for t in tokens[img] for w in t]
        stats[name] = {
            "num_images": len(imgs),
            "num_captions": len(enc),
            "caption_len_mean": sum(raw_lens) / max(len(raw_lens), 1),
            "caption_len_hist": dict(sorted(Counter(raw_lens).items())),
            "pct_truncated": 100 * truncated / max(len(enc), 1),
            "pct_unk_tokens": 100 * n_unk / max(n_tok, 1),
            "gender_word_counts": {g: sum(w in ws for w in all_words) for g, ws in GENDER_WORDS.items()},
        }

    json.dump({"itos": itos}, open(out / "vocab.json", "w"))
    json.dump(stats, open(out / "stats.json", "w"), indent=2)
    print(json.dumps({k: (v if not isinstance(v, dict) else
                          {kk: vv for kk, vv in v.items() if kk != "caption_len_hist"})
                      for k, v in stats.items()}, indent=2))


if __name__ == "__main__":
    main()
