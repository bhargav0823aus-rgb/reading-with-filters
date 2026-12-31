# Code map: Text Classification Using a CNN

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [model.py](../src/textfilters/model.py) | The CNN, and logistic regression to compare with. | nothing else here |
| [data.py](../src/textfilters/data.py) | Prepares the three tasks. | [groups.py](#groupspy) |
| [groups.py](../src/textfilters/groups.py) | Works out which training snippets were cut from the same sentence. | nothing else here |
| [evaluate.py](../src/textfilters/evaluate.py) | Trains both models on all tasks and compares them. | [data.py](#datapy), [model.py](#modelpy) |
| [plots.py](../src/textfilters/plots.py) | Draws one filter at work, and the results. | [model.py](#modelpy) |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## model.py

The CNN, and logistic regression to compare with.

The table of numbers changes its shape a few times on its way through the model, and the comments name the shape at every step. `windows` is the only trick: it cuts out all windows at once, without a loop over the text.

`WordSum` is logistic regression, written in the same style. Both models can be trained and tested by exactly the same code, which makes the comparison fair.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`windows()`](../src/textfilters/model.py#L9) | Cuts out every group of neighbouring words<br>*Takes* `x`, `width` | A filter looks at one such group at a time | `Filters.forward` |
| [`class Filters`](../src/textfilters/model.py#L14) | A set of filters that all cover the same number of words | The main building block of a CNN | `TextCNN.__init__` |
| [`.__init__()`](../src/textfilters/model.py#L17) | Starts every filter with small random numbers<br>*Takes* `width`, `numbers`, `count` | They become useful through training | runs when you create one |
| [`.forward()`](../src/textfilters/model.py#L23) | Slides every filter over the text and reports the matches<br>*Takes* `x` | This is the convolution | runs when you call the object, as in `x(...)` |
| [`class TextCNN`](../src/textfilters/model.py#L27) | Looks up words, runs the filters, keeps the best matches and decides | This is the whole model, from words to an answer | `compare` in evaluate.py, `one_filter` in plots.py |
| [`.__init__()`](../src/textfilters/model.py#L28) | Creates the word vectors and filters of three widths<br>*Takes* `vocab`, `classes`, `numbers=128`, `count=128`, `widths=(2, 3, 4)`, `drop=0.5` | Two, three and four words | runs when you create one |
| [`.look_up()`](../src/textfilters/model.py#L35) | Turns word numbers into word vectors<br>*Takes* `ids` | Filler must stay silent, so it becomes zeros | `.matches()`, `favourite_phrases` in evaluate.py, `one_filter` in plots.py |
| [`.matches()`](../src/textfilters/model.py#L38) | Gives the best match of each filter<br>*Takes* `ids` | Where it was found does not matter | `.forward()` |
| [`.forward()`](../src/textfilters/model.py#L43) | Turns the best matches into class scores<br>*Takes* `ids` | Hides half of the filters while learning | runs when you call the object, as in `x(...)` |
| [`class WordSum`](../src/textfilters/model.py#L50) | Adds up one number per word and word pair | Logistic regression: the baseline | `compare` in evaluate.py |
| [`.__init__()`](../src/textfilters/model.py#L53) | Starts every number at zero<br>*Takes* `pieces`, `classes` | It has no opinion before it has seen data | runs when you create one |
| [`.forward()`](../src/textfilters/model.py#L57) | Adds up the numbers for a text<br>*Takes* `ids` | Knows nothing about where the words were | runs when you call the object, as in `x(...)` |

## data.py

Prepares the three tasks.

The three tasks come out in the same form: lists of words and a list of labels. The puzzle is made up here. Its middle word is drawn from 50,000 invented ones, so the models cannot learn it by heart as part of a phrase.

In `Vocab`, number 0 is filler for short texts and number 1 stands for every rare word.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`split()`](../src/textfilters/data.py#L18) | Turns an article into lower-case words<br>*Takes* `text` | The same cleaning for every article | `load` |
| [`pairs()`](../src/textfilters/data.py#L23) | Adds every pair of neighbouring words<br>*Takes* `words` | Gives logistic regression a little sense of order | `compare` in evaluate.py |
| [`puzzle()`](../src/textfilters/data.py#L27) | Makes texts where only the order of words matters<br>*Takes* `n`, `seed` | A fair test of what filters can do that counting cannot | `load` |
| [`load()`](../src/textfilters/data.py#L42) | Reads one of the three tasks<br>*Takes* `task`, `name` | News, reviews or the puzzle | `compare` in evaluate.py |
| [`hold_back()`](../src/textfilters/data.py#L53) | Sets texts aside for checking during training<br>*Takes* `task`, `texts`, `n=5000` | Keeps snippets of one review together | `compare` in evaluate.py |
| [`class Vocab`](../src/textfilters/data.py#L63) | Gives every common word a number | The models work with numbers | `compare` in evaluate.py |
| [`.__init__()`](../src/textfilters/data.py#L66) | Counts the words and keeps the common ones<br>*Takes* `texts`, `at_least` | Rare words share one number | runs when you create one |
| [`.__len__()`](../src/textfilters/data.py#L71) | Says how many words there are | The model needs to know this | runs for `len(x)` |
| [`.number()`](../src/textfilters/data.py#L74) | Turns texts into a table of numbers<br>*Takes* `texts`, `shortest=0`, `unknown=True` | Short texts are filled up with zeros | `compare` in evaluate.py, `main` in evaluate.py |

## groups.py

Works out which training snippets were cut from the same sentence.

The snippets are sorted from long to short. Each one is compared with the longer ones: if it is found inside one of them, it joins that group, and otherwise it starts a new group. To avoid comparing everything with everything, it only looks at groups that contain the rarest word of the snippet.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`group_by_sentence()`](../src/textfilters/groups.py#L10) | Gives every snippet a group number, shared by all snippets of one sentence<br>*Takes* `texts` | Pieces of one sentence must not land in both training and checking, or the check is far too easy | `hold_back` in data.py |

## evaluate.py

Trains both models on all tasks and compares them.

`compare` does the same six things for each task: load, hold some texts back, train both models, test them, shuffle the words, and test them again. `favourite_phrases` then asks each filter of the news model what it reacts to most strongly.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`predict()`](../src/textfilters/evaluate.py#L14) | Gives the answer for every text<br>*Takes* `model`, `x`, `size=1024` | Used for checking and testing | `compare`, `train` |
| [`trim()`](../src/textfilters/evaluate.py#L21) | Removes columns that are only filler<br>*Takes* `x` | Saves time on short texts | `train` |
| [`train()`](../src/textfilters/evaluate.py#L26) | Trains one model and keeps its best round<br>*Takes* `model`, `x`, `y`, `xv`, `yv`, `rounds`, `rate`, `name` and 1 more | Both models get the same treatment | `compare`, `predict` |
| [`interval()`](../src/textfilters/evaluate.py#L45) | Shows how much a score could vary by chance<br>*Takes* `ok`, `seed=0` | Tells you which gaps to trust | `compare` |
| [`favourite_phrases()`](../src/textfilters/evaluate.py#L52) | Finds the phrases that excite the strongest filters<br>*Takes* `model`, `vocab`, `texts`, `x`, `top=6` | Shows what the filters have learned | `main` |
| [`compare()`](../src/textfilters/evaluate.py#L74) | Runs both models on one task, also with shuffled words<br>*Takes* `task`, `device` | Shuffling shows how much a model relies on order | `main` |
| [`main()`](../src/textfilters/evaluate.py#L106) | Runs all three tasks and saves the results | Produces the numbers in the README | you, from the command line |

## plots.py

Draws one filter at work, and the results.

The picture of the single filter comes from the model that solved the puzzle. The code picks the filter that this model relies on most and shows its answer at each position.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`one_filter()`](../src/textfilters/plots.py#L20) | Shows what one real filter reports for three sentences<br>*Takes* `path` | Makes a filter visible | `main` |
| [`main()`](../src/textfilters/plots.py#L54) | Draws the filter and the comparison | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L15) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_textfilters.py](../tests/test_textfilters.py)**

- Windows by hand
- Filters match pytorch
- A phrase is found anywhere in the text
- Order matters to the cnn but not to a sum of words
- Learns a rule about order
- The puzzle can only be solved by order
- Text handling
