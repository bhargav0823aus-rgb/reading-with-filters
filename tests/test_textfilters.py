import torch

from textfilters.data import Vocab, pairs, puzzle, split
from textfilters.model import Filters, TextCNN, WordSum, windows


def test_windows_by_hand():
    x = torch.arange(8.0).view(1, 4, 2)  # four words with two numbers each
    assert windows(x, 3).tolist() == [[[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]]]


def test_filters_match_pytorch():
    torch.manual_seed(0)
    mine, other = Filters(3, 5, 7), torch.nn.Conv1d(5, 7, 3)
    with torch.no_grad():
        other.weight.copy_(mine.weight.view(3, 5, 7).permute(2, 1, 0))
        other.bias.copy_(mine.bias)
    x = torch.randn(2, 9, 5)
    assert torch.allclose(mine(x), torch.relu(other(x.transpose(1, 2))).transpose(1, 2), atol=1e-6)


def test_a_phrase_is_found_anywhere_in_the_text():
    torch.manual_seed(0)
    model = TextCNN(20, 2, 8, 6, (2, 3)).eval()
    early, late = torch.tensor([[0, 0, 7, 8, 9, 0, 0, 0, 0, 0]]), torch.tensor([[0, 0, 0, 0, 0, 7, 8, 9, 0, 0]])
    assert torch.allclose(model.matches(early), model.matches(late))


def test_order_matters_to_the_cnn_but_not_to_a_sum_of_words():
    torch.manual_seed(0)
    a, b = torch.tensor([[3, 4, 5, 6, 7]]), torch.tensor([[7, 5, 3, 6, 4]])
    cnn, words = TextCNN(20, 2, 8, 6).eval(), WordSum(20, 2)
    torch.nn.init.normal_(words.weight), torch.nn.init.normal_(cnn.out)
    assert not torch.allclose(cnn(a), cnn(b)) and torch.allclose(words(a), words(b))


def test_learns_a_rule_about_order():
    """Class 1 if word 2 comes straight before word 3. Both classes contain the same words."""
    torch.manual_seed(0)
    x = torch.randint(4, 12, (400, 8))
    y, at = torch.randint(2, (400,)), torch.randint(0, 6, (400,))
    for i in range(400):
        x[i, at[i]: at[i] + 2] = torch.tensor([2, 3] if y[i] else [3, 2])
    model, step = TextCNN(12, 2, 16, 16, (2,), drop=0.0), None
    step = torch.optim.Adam(model.parameters(), 0.01)
    for _ in range(80):
        loss = torch.nn.functional.cross_entropy(model(x[:300]), y[:300])
        step.zero_grad()
        loss.backward()
        step.step()
    assert (model(x[300:]).argmax(1) == y[300:]).float().mean() > 0.95


def test_the_puzzle_can_only_be_solved_by_order():
    texts, labels = puzzle(100, 0)
    for text, label in zip(texts, labels.tolist()):
        assert text.count("not") == text.count("good") == 1
        assert text.index("good") - text.index("not") == (2 if label else -2)


def test_text_handling():
    assert split("Oil #39;s up 5% &lt;b&gt;today&lt;/b&gt; - Reuters") == ["oil", "'s"[1:], "up", "5", "%", "today", "reuters"]
    assert pairs(["a", "b", "c"]) == ["a", "b", "c", "a b", "b c"]
    v = Vocab([["a", "b"], ["a"]], 2)
    assert v.number([["a", "z"], ["a"]]).tolist() == [[2, 1], [2, 0]] and v.number([["a", "z"]], unknown=False).tolist() == [[2]]
