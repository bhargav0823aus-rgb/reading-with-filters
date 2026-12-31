"""Show one real filter sliding over a sentence, and the results. Run evaluate first."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .model import TextCNN  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})
EXAMPLES = ["the film was not very good to be honest", "a good film but not a great one", "it was good and not too long"]


@torch.no_grad()
def one_filter(path):
    """Take the filter that the puzzle model relies on most, and show what it reports at each position."""
    saved = torch.load("artifacts/puzzle.pt", map_location="cpu")
    model = TextCNN(len(saved["names"]), 2).eval()
    model.load_state_dict(saved["state"])
    index = {w: i for i, w in enumerate(saved["names"])}
    layer = model.filters[1]  # the filters that are three words wide
    ids = torch.tensor([[index.get(w, 1) for w in EXAMPLES[0].split()]])
    push = (model.out[:, 1] - model.out[:, 0])[model.filters[0].weight.shape[1]:][: layer.weight.shape[1]]
    best = int((layer(model.look_up(ids)).amax(1)[0] * push).argmax())
    fig, axes = plt.subplots(len(EXAMPLES), 1, figsize=(10, 5.4), sharey=True)
    for ax, text in zip(axes, EXAMPLES):
        words = text.split()
        ids = torch.tensor([[index.get(w, 1) for w in words]])
        report = layer(model.look_up(ids))[0, :, best].numpy()
        top = int(report.argmax())
        strong = report[top] > 2
        ax.bar(np.arange(len(report)) + 1, report, width=0.75, color=[GREEN if i == top and strong else "#c9d8ea" for i in range(len(report))])
        for i, v in enumerate(report):
            ax.text(i + 1, v + 0.15, f"{v:.1f}", ha="center", fontsize=8.5, color="#444")
        ax.set_xticks(range(len(words)), words, fontsize=11)
        for i, label in enumerate(ax.get_xticklabels()):
            if strong and top <= i < top + 3:
                label.set_color(GREEN)
                label.set_fontweight("bold")
        ax.set(xlim=(-0.6, 8.6), ylabel="match")
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"best match: {report[top]:.1f}", loc="right", fontsize=10, color=GREEN if strong else GREY)
    axes[0].set_title("One filter, looking for “not … good”. Each bar is centred on the three words it covers.", loc="left", fontsize=10.5)
    axes[0].set_ylim(0, max(a.patches[i].get_height() for a in axes for i in range(len(a.patches))) * 1.25)
    fig.tight_layout()
    fig.savefig(path)


def main():
    one_filter("images/one-filter.png")
    m = json.loads(Path("results/metrics.json").read_text())
    titles = {"puzzle": "Made-up puzzle\n(only order matters)", "news": "News articles\n(which section?)", "reviews": "Film reviews\n(positive or not?)"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for ax, (task, title) in zip(axes, titles.items()):
        r = m[task]["test_results"]
        for i, (name, colour) in enumerate((("logistic regression, words and pairs", GREY), ("CNN", BLUE))):
            normal, mixed = 100 * r[name]["accuracy"], 100 * r[name]["accuracy_when_words_are_shuffled"]
            ax.bar(i - 0.19, normal, 0.36, color=colour)
            ax.bar(i + 0.19, mixed, 0.36, color=colour, alpha=0.35, hatch="///", edgecolor="white")
            ax.text(i - 0.19, normal + 1, f"{normal:.1f}", ha="center", fontsize=9)
            ax.text(i + 0.19, mixed + 1, f"{mixed:.1f}", ha="center", fontsize=9, color="#666")
        ax.axhline(100 / (4 if task == "news" else 2), color="#444", lw=1, ls=":")
        ax.set_xticks([0, 1], ["logistic\nregression", "CNN"])
        ax.set_title(title, fontsize=10.5)
        ax.set_ylim(0, 112)
    axes[0].set_ylabel("Accuracy (%)")
    fig.text(0.5, 0.01, "Solid: normal text.  Striped: the same texts with their words shuffled.  Dotted line: guessing.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig("results/scores.png")


if __name__ == "__main__":
    main()
