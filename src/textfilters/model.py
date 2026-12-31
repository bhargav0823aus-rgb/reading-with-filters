"""Slide small windows over a text. Each filter looks for one kind of phrase and reports the best match it found.

PyTorch supplies tensors and gradients. The sliding, the filters and the pooling are written out here.
"""
import torch
from torch import nn


def windows(x, width):
    """(texts, words, numbers) -> (texts, positions, width x numbers): every group of `width` neighbouring words."""
    return x.unfold(1, width, 1).transpose(2, 3).flatten(2)


class Filters(nn.Module):
    """`count` filters, each `width` words wide. The same filter is used at every position, so it finds its phrase anywhere."""

    def __init__(self, width, numbers, count):
        super().__init__()
        self.width = width
        self.weight = nn.Parameter(torch.empty(width * numbers, count).uniform_(-1, 1) * (6 / (width * numbers + count)) ** 0.5)
        self.bias = nn.Parameter(torch.zeros(count))

    def forward(self, x):
        return torch.relu(windows(x, self.width) @ self.weight + self.bias)  # (texts, positions, filters)


class TextCNN(nn.Module):
    def __init__(self, vocab, classes, numbers=128, count=128, widths=(2, 3, 4), drop=0.5):
        super().__init__()
        self.vectors = nn.Parameter(torch.randn(vocab, numbers) * 0.1)
        self.filters = nn.ModuleList(Filters(w, numbers, count) for w in widths)
        self.out = nn.Parameter(torch.zeros(count * len(widths), classes))
        self.bias, self.drop, self.widest = nn.Parameter(torch.zeros(classes)), drop, max(widths)

    def look_up(self, ids):
        return self.vectors[ids] * (ids > 0)[..., None]  # 0 is filler, and must stay silent

    def matches(self, ids):
        """The best match of each filter, wherever in the text it was."""
        x = self.look_up(ids)
        return torch.cat([f(x).amax(1) for f in self.filters], 1)

    def forward(self, ids):
        best = self.matches(ids)
        if self.training:  # hide half of the filters at random, so that no single one becomes too important
            best = best * (torch.rand_like(best) > self.drop) / (1 - self.drop)
        return best @ self.out + self.bias


class WordSum(nn.Module):
    """Logistic regression: every word and word pair has a number for each class, and the numbers are added up."""

    def __init__(self, pieces, classes):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.zeros(pieces, classes)), nn.Parameter(torch.zeros(classes))

    def forward(self, ids):
        return (self.weight[ids] * (ids > 0)[..., None]).sum(1) + self.bias
