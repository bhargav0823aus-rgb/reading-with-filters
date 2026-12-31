# Reading With Filters

<!-- series -->
*Project 15 of 20 in my NLP from scratch series. Previous: [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory) · next: [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention)*
<!-- /series -->

A convolutional neural network (CNN) is best known for looking at pictures. It can also read. It slides small windows over a sentence, and each **filter** looks for one kind of phrase: *not … good*, or *hostages kidnapped in Iraq*.

This project builds one from scratch. Then it asks a fair question: does it beat simply counting words?

## One filter at work

This is a real filter from a trained model. It covers three words at a time, and reports how well they match what it is looking for.

![One filter sliding over three sentences](images/one-filter.png)

It has learned the pattern *not*, any word, *good*. It finds it in the first sentence, and stays quiet for the other two, even though they contain *not* and *good* as well.

The model then keeps only the **best match** from each filter and forgets where it was. So a phrase counts the same at the start or the end of a text.

## How the code works

The whole model is in [model.py](src/textfilters/model.py). Each word is a list of 128 numbers.

### 1. Cut out every window

```python
def windows(x, width):
    return x.unfold(1, width, 1).transpose(2, 3).flatten(2)
```

A text of 10 words has 8 windows that are three words wide.

### 2. Compare each window with every filter

```python
return torch.relu(windows(x, self.width) @ self.weight + self.bias)
```

A filter is just a list of numbers, as long as one window. Multiply and add up: a large result means a good match. `relu` turns everything below zero into "no match". A test checks that this gives the same answer as PyTorch's own convolution.

### 3. Keep the best match, then decide

```python
best = torch.cat([f(x).amax(1) for f in self.filters], 1)
return best @ self.out + self.bias
```

There are 128 filters for each of three widths (two, three and four words), so every text becomes 384 numbers: "how strongly did I find this phrase?". The last step adds them up for each class.

## Does it beat counting words?

I compared it with logistic regression, which gives a number to every word and every pair of neighbours and adds them up. It has no idea where in the text they were.

![Results](results/scores.png)

| Task | Logistic regression | CNN |
|---|---|---|
| **Made-up puzzle.** Is it *not (any word) good*, or *good (any word) not*? | 50.0% | **100%** |
| **News.** World, sports, business or technology? | **92.2%** | 91.6% |
| **Film reviews.** Positive or negative? | **81.3%** | 80.5% |

- **When order is everything, the CNN wins completely.** In the puzzle, both classes contain the same words, and the one in the middle is almost never the same twice. Counting words can only guess.
- **On real tasks, counting words is just as good, or slightly better.** On the reviews the gap is too small to be sure of. On the news, logistic regression is right on 193 articles where the CNN is wrong, against 150 the other way round.

**Why?** The striped bars show the same texts with their words shuffled. On the news, both models lose only about one point. *Iraq*, *minister* and *hostage* point to world news in any order. **You cannot win by understanding order on a task that does not need it.** The CNN also has more numbers to learn, and starts to overfit after two or three rounds.

On the reviews, shuffling costs the CNN 2 points and logistic regression almost nothing. So the CNN does use order there. It just does not gain enough from it.

## What the filters learned

For each news section, some phrases that excite one of its strongest filters:

| Section | Phrases |
|---|---|
| World | *hostages kidnapped in iraq*, *iraqis kidnapped in iraq*, *hostages freed in iraq* |
| Sports | *pakistan cricket captain*, *nba preseason opener*, *national cricket team* |
| Business | *treasuries new york reuters*, *retailers new york reuters* |
| Technology | *nasa astronaut*, *borland software*, *browser software* |

The first row shows a filter grouping similar words by itself: *kidnapped*, *freed*, *hostages*, *iraqis*.

It also shows a **shortcut**. Several of the strongest "World" filters respond to *afp*, the name of a news agency. That works on this data, but it says who wrote the story, not what it is about. On news from another source, it would not help.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 32 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                  # needs no data
python download.py                # 23 MB
python -m textfilters.evaluate    # about 2 minutes on a laptop GPU
python -m textfilters.plots
```

## Limits

- The word vectors start from random numbers. Published results show that starting from vectors trained on far more text helps CNNs a lot. I did not test that here.
- The widest filter sees four words. It cannot connect words that are further apart.
- One random seed for each task. 21 of the 7,600 news test articles also appear in the training data. I left them in, because everyone uses the same test set.

## Credits

- Kim, *Convolutional Neural Networks for Sentence Classification* (2014), for this design
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), Zhang, Zhao and LeCun (2015)
- SST-2, Socher et al. (2013). Its snippets overlap, so I hold back whole sentences for checking. I explain why in [good-review-bad-review](https://github.com/bhargav0823aus-rgb/good-review-bad-review)

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. **Reading With Filters**: convolutional network (you are here)
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
