# Text Classification Using a CNN

A convolutional neural network (CNN) is best known for looking at pictures. It can also read. It slides small windows over a sentence, and each **filter** looks for one kind of phrase: *not … good*, or *hostages kidnapped in Iraq*.

This project builds one from scratch. Then it asks a fair question: does it beat simply counting words?

## Where this is used

Convolutional networks became famous through pictures. In the 1990s they read handwritten numbers on cheques, and in 2012 a much larger one won a big image recognition contest and started the current wave of artificial intelligence.

The step to language is smaller than it seems. A picture is a grid of points, and neighbouring points belong together. A sentence is a row of words, and neighbouring words belong together. In 2014 Yoon Kim showed that a very simple version of the idea works well for sorting sentences into groups. That is the version built here.

Such networks are still used where speed matters. A recurrent network has to read one word after another. A CNN looks at all positions at the same moment, which suits a graphics card perfectly. Sound recordings and DNA are often read in this way too.

### The words used on this page

| Term | Meaning |
|---|---|
| Filter | a list of learned numbers that describes one kind of phrase |
| Window | a group of neighbouring words, seen through the filter at one position |
| Width | how many words the window covers |
| Pooling | keeping only the best match of each filter and forgetting the rest |
| Overfitting | learning the training texts by heart, and getting worse on new ones |

## One filter at work

This is a real filter from a trained model. It covers three words at a time, and reports how well they match what it is looking for.

![One filter sliding over three sentences](images/one-filter.png)

It has learned the pattern *not*, any word, *good*. It finds it in the first sentence, and stays quiet for the other two, even though they contain *not* and *good* as well.

The model then keeps only the **best match** from each filter and forgets where it was. So a phrase counts the same at the start or the end of a text.

### The same filter, worked out by hand

In the real model, each word is a list of 128 numbers. Two are enough to see the idea: "how negative is this word?" and "how much praise is in it?".

| Word | Negative | Praise |
|---|---|---|
| not | 1 | 0 |
| good | 0 | 1 |
| every other word | 0 | 0 |

A filter that is three words wide has a number for each place in the window. Ours wants a negative word first and praise at the end: (2, 0), (0, 0), (0, 2). From the sum it subtracts 3.

| Window | Sum | Minus 3 | After `relu` |
|---|---|---|---|
| not very good | 2 × 1 + 2 × 1 = 4 | 1 | **1**, a match |
| good but not | 2 × 0 + 2 × 0 = 0 | −3 | 0 |
| a good film | 0 | −3 | 0 |

The second window contains the same two words. They are in the wrong places, so they do not count. That is how a filter can see order, while a list of words cannot. And because the filter is moved over the whole text, it finds its phrase anywhere.

## How the code works

The whole model is in [model.py](src/textfilters/model.py). Each word is a list of 128 numbers.

This is what happens to a text of ten words on its way through the model:

![From ten words to four scores](images/shapes.png)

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

**Where are the numbers?** The model for the news has 4.7 million numbers to learn. 97% of them are the lists for the 35,398 words. The filters need only 147,840, because each of them is used again at every position. That is the strength of the idea: what a filter has learned at the beginning of a text, it also knows at the end.

**Two safety measures.** While learning, half of the 384 matches are switched off at random in each step (*dropout*). The model cannot rely on a single filter and has to spread its knowledge. And after each round, it is checked on texts that were kept aside. In the end, the best round is used and not the last one.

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

### How the shuffled test works

After training, the words of every test text are put into a random order, five times. If a model loses a lot, it was using the order. If it loses nothing, it only looked at which words are there.

| | Logistic regression | CNN |
|---|---|---|
| Puzzle, normal → shuffled | 50.0% → 50.5% | 100% → 50.7% |
| News | 92.2% → 91.3% | 91.6% → 90.6% |
| Reviews | 81.3% → 81.1% | 80.5% → 78.5% |

The puzzle shows that the test works: without the right order, the CNN falls to the level of guessing.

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

## Questions you might ask

**Why three different widths?** Phrases have different lengths. *Not good* needs a window of two words and *not very good* one of three. With several widths, the model does not have to decide in advance.

**Why keep only the best match?** Texts have different lengths, but the last step needs a fixed number of values. The best match also answers a sensible question: "does this phrase appear at all?". The price is that the model cannot tell whether it appeared once or five times, or in which half of the text.

**Why is there no gain on the news?** Because the task is easy in a particular way. A few typical words are enough to recognise a sports report. A method can only show its strength where a simpler one fails.

**What would come next?** Starting from word vectors that were trained on much more text. Then the model would know from the beginning that *superb* and *excellent* are close to each other, even if one of them is rare in the reviews.

## Limits

- The word vectors start from random numbers. Published results show that starting from vectors trained on far more text helps CNNs a lot. I did not test that here.
- The widest filter sees four words. It cannot connect words that are further apart.
- One random seed for each task. 21 of the 7,600 news test articles also appear in the training data. I left them in, because everyone uses the same test set.

## Credits

- Kim, *Convolutional Neural Networks for Sentence Classification* (2014), for this design
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), Zhang, Zhao and LeCun (2015)
- SST-2, Socher et al. (2013). Its snippets overlap, so I hold back whole sentences for checking. I explain why in [sentiment-analysis-using-logistic-regression](https://github.com/bhargav0823aus-rgb/sentiment-analysis-using-logistic-regression)
