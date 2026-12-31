"""Find which training snippets come from the same sentence.

SST-2 cuts each sentence into many overlapping snippets. "a gorgeous , witty film" gives "gorgeous , witty film",
"witty film" and so on, each as a separate training row. If snippets of one sentence land in both the training and
the checking part, the check is far too easy. So whole sentences must stay together.
"""
from collections import defaultdict


def group_by_sentence(texts):
    """Returns one group number per text. A text belongs to the first longer text that contains it."""
    texts = [" ".join(t.lower().split()) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i].split()))
    containing, group, roots = defaultdict(list), [0] * len(texts), []
    for i in order:
        padded, words = f" {texts[i]} ", set(texts[i].split())
        rarest = min((containing[w] for w in words), key=len, default=[])
        home = next((g for g in rarest if padded in roots[g]), None)
        if home is None:  # nothing longer contains it, so it starts its own group
            home = len(roots)
            roots.append(padded)
            for w in words:
                containing[w].append(home)
        group[i] = home
    return group
