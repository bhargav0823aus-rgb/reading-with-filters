"""Compare the CNN with logistic regression on two tasks, and see what the filters learned."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import SECTIONS, Vocab, hold_back, load, pairs
from .model import TextCNN, WordSum


@torch.no_grad()
def predict(model, x, size=1024):
    model.eval()
    out = torch.cat([model(x[i:i + size]).argmax(1) for i in range(0, len(x), size)])
    model.train()
    return out


def trim(x):
    """Drop columns that are only filler."""
    return x[:, : max(int((x > 0).sum(1).max()), 5)]


def train(model, x, y, xv, yv, rounds, rate, name, size=256):
    step, best, start = torch.optim.Adam(model.parameters(), rate), (0, None, 0), time.time()
    for r in range(1, rounds + 1):
        order, total = torch.randperm(len(x), device=x.device), 0.0
        for i in range(0, len(x), size):
            pick = order[i:i + size]
            loss = torch.nn.functional.cross_entropy(model(trim(x[pick])), y[pick])
            step.zero_grad(set_to_none=True)
            loss.backward()
            step.step()
            total += loss.item() * len(pick)
        score = (predict(model, xv) == yv).float().mean().item()
        print(f"{name} round {r}: loss {total / len(x):.3f}, validation {score:.4f}, {time.time() - start:.0f}s", flush=True)
        if score > best[0]:
            best = (score, {k: v.detach().clone() for k, v in model.state_dict().items()}, r)
    model.load_state_dict(best[1])
    return round(best[0], 4), best[2], round(time.time() - start)


def interval(ok, seed=0):
    rng = np.random.default_rng(seed)
    means = ok[rng.integers(0, len(ok), (1000, len(ok)))].mean(1)
    return [round(float(v), 4) for v in np.percentile(means, (2.5, 97.5))]


@torch.no_grad()
def favourite_phrases(model, vocab, texts, x, top=6):
    """For the filters that matter most to each section, the phrases that excite them most."""
    model.eval()
    out, offset = {s: [] for s in SECTIONS}, 0
    push = model.out - model.out.mean(1, keepdim=True)
    for f in model.filters:
        peaks, places = zip(*((v.cpu(), p.cpu()) for v, p in (f(model.look_up(x[i:i + 512])).max(1) for i in range(0, len(x), 512))))
        peaks, places = torch.cat(peaks), torch.cat(places)
        for k in range(peaks.shape[1]):
            weight = push[offset + k].cpu() * peaks[:, k].mean()
            c, seen = int(weight.argmax()), []
            for i in peaks[:, k].argsort(descending=True)[:200].tolist():
                phrase = " ".join(texts[i][places[i, k]: places[i, k] + f.width])
                if phrase not in seen and len(phrase.split()) == f.width:
                    seen.append(phrase)
                if len(seen) == top:
                    break
            out[SECTIONS[c]].append((float(weight[c]), f.width, seen))
        offset += peaks.shape[1]
    return {s: [{"width": w, "phrases": p} for _, w, p in sorted(v, key=lambda r: -r[0])[:5]] for s, v in out.items()}


def compare(task, device):
    """Train both models on one task. Then shuffle the words of every test text, to see how much each model relies on their order."""
    torch.manual_seed(0)
    texts, y = load(task, "train")
    test_texts, test_y = load(task, "test")
    seen, classes = {" ".join(t) for t in texts}, int(y.max()) + 1
    kept, held = hold_back(task, texts)
    pick = lambda ids: ([texts[i] for i in ids], y[ids].to(device))
    (tr, ytr), (va, yva), yte = pick(kept), pick(held), test_y.to(device)
    vocab, phrase = Vocab(tr, 3 if task == "news" else 2), Vocab([pairs(t) for t in tr], 2)
    print(f"{task}: {len(tr)} texts, {len(vocab)} words, {len(phrase)} words and pairs", flush=True)
    cnn, words = TextCNN(len(vocab), classes).to(device), WordSum(len(phrase), classes).to(device)
    report = {"train": len(tr), "validation": len(va), "test": len(test_texts), "words": len(vocab), "words_and_pairs": len(phrase),
              "test_texts_also_in_training": sum(" ".join(t) in seen for t in test_texts), "test_results": {}}
    rng, results = np.random.default_rng(0), {}
    shuffles = [[list(rng.permutation(t)) for t in test_texts] for _ in range(5)]
    for name, model, number, rate, rounds in (
            ("logistic regression, words and pairs", words, lambda ts: phrase.number([pairs(t) for t in ts], 5, unknown=False).to(device), 3e-3, 5),
            ("CNN", cnn, lambda ts: vocab.number(ts, 5).to(device), 1e-3, 6)):
        validation, best, seconds = train(model, number(tr), ytr, number(va), yva, rounds, rate, name)
        ok = (predict(model, number(test_texts)) == yte).cpu().numpy()
        mixed = [(predict(model, number(s)) == yte).float().mean().item() for s in shuffles]
        results[name] = ok
        report["test_results"][name] = {"accuracy": round(float(ok.mean()), 4), "interval": interval(ok), "validation": validation, "best_round": best, "seconds": seconds,
                                        "numbers_learned": sum(p.numel() for p in model.parameters()),
                                        "accuracy_when_words_are_shuffled": round(float(np.mean(mixed)), 4)}
        print(name, report["test_results"][name], flush=True)
    a, b = results.values()
    report["only_one_is_right"] = {"logistic regression": int((a & ~b).sum()), "CNN": int((b & ~a).sum())}
    return report, cnn, vocab, tr


def main():
    device, report = "cuda" if torch.cuda.is_available() else "cpu", {}
    Path("results").mkdir(exist_ok=True), Path("artifacts").mkdir(exist_ok=True)
    for task in ("puzzle", "news", "reviews"):
        report[task], cnn, vocab, tr = compare(task, device)
        if task == "news":
            report[task]["favourite_phrases"] = favourite_phrases(cnn, vocab, tr[:30_000], vocab.number(tr[:30_000], 5).to(device))
        torch.save({"state": cnn.cpu().state_dict(), "names": vocab.names}, f"artifacts/{task}.pt")
        Path("results/metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
