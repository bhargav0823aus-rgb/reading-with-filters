import html
import os
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

from .groups import group_by_sentence

DATA = Path(os.environ.get("DATA_DIR", "data"))
SECTIONS = ["World", "Sports", "Business", "Sci/Tech"]
MOST_WORDS = 80


def split(text):
    text = re.sub(r"<[^>]+>", " ", html.unescape(html.unescape(text.replace("#39;", "'").replace("\\", " "))))
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+|[$%]", text.lower())[:MOST_WORDS]


def pairs(words):
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


def puzzle(n, seed):
    """Made-up texts where only the order matters: "not <any word> good" is class 1, and "good <any word> not" is class 0.

    Both classes contain exactly the same words, and the word in the middle is almost never the same twice.
    """
    rng, texts, labels = random.Random(seed), [], []
    for i in range(n):
        text = [f"w{rng.randrange(50_000)}" for _ in range(12)]
        at = rng.randrange(10)
        text[at], text[at + 2] = ("not", "good") if i % 2 else ("good", "not")
        texts.append(text)
        labels.append(i % 2)
    return texts, torch.tensor(labels)


def load(task, name):
    """task: "news" (which section is it from?), "reviews" (is it positive?) or "puzzle" (made up, see above)."""
    if task == "puzzle":
        return puzzle(20_000, 0) if name == "train" else puzzle(2000, 1)
    if task == "news":
        t = pd.read_parquet(DATA / f"agnews_{name}.parquet")
        return [split(x) for x in t["text"]], torch.tensor(t["label"].to_numpy())
    t = pd.read_parquet(DATA / f"sst2_{'train' if name == 'train' else 'validation'}.parquet")
    return [x.lower().split() for x in t["sentence"]], torch.tensor(t["label"].to_numpy())


def hold_back(task, texts, n=5000):
    """Texts to check on while learning. Reviews are cut into overlapping snippets, so there whole sentences are held back."""
    order = torch.randperm(len(texts), generator=torch.Generator().manual_seed(0)).tolist()
    if task != "reviews":
        return order[n:], order[:n]
    group = group_by_sentence([" ".join(t) for t in texts])
    held = set(torch.randperm(max(group) + 1, generator=torch.Generator().manual_seed(0))[:500].tolist())
    return [i for i in order if group[i] not in held], [i for i in order if group[i] in held]


class Vocab:
    """0 is filler and 1 stands for every rare word."""

    def __init__(self, texts, at_least):
        counts = Counter(w for t in texts for w in t)
        self.names = ["", "?"] + [w for w, c in counts.most_common() if c >= at_least]
        self.index = {w: i for i, w in enumerate(self.names)}

    def __len__(self):
        return len(self.names)

    def number(self, texts, shortest=0, unknown=True):
        rows = [[self.index.get(w, 1) for w in t if unknown or w in self.index] for t in texts]
        width = max(shortest, max(map(len, rows)))
        return torch.tensor([r + [0] * (width - len(r)) for r in rows])
