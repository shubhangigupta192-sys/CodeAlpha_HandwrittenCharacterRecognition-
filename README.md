# Handwritten character recognition (EMNIST ByClass, 62 classes)

A PyTorch CNN trained from scratch on EMNIST ByClass to recognise 62 handwritten
classes: the digits `0-9`, the uppercase letters `A-Z` and the lowercase letters
`a-z`. It comes with a Streamlit app for uploaded images and mouse drawings, a
command-line predictor, a script that scores your own handwriting, and an
experimental reader for a whole page of block capitals.

No pretrained weights are used, and the official test split is only touched by
the evaluation command.

## Results

**EMNIST ByClass official test split** — 116,323 images, produced by
`python -m hwr.evaluate` and stored in `artifacts/metrics.json`:

| Metric | Value |
| --- | --- |
| Accuracy | **85.81%** |
| Top-3 accuracy | **99.03%** |
| Macro precision / recall / F1 | 0.7549 / 0.7106 / 0.7104 |
| Weighted precision / recall / F1 | 0.8426 / 0.8581 / 0.8398 |

The checkpoint these numbers come from is `models/best.pt`, epoch 2 of the run
recorded in `artifacts/history.json`, with a validation accuracy of 85.88% on a
5% split carved out of the training data.

**Single images through `predict.py`** — the first 20 images of the official
test split, saved as PNG files and passed through the command-line tool:
**17/20 correct (85.0%)**. The same images inverted (black on white, 5 of them):
**4/5 correct, 80.0%**, with exactly the same probabilities as the originals,
which confirms the automatic polarity detection.

Those two checks are small samples of the same data, so they are listed here only
as evidence that the file-based path works, not as extra accuracy claims.

**Your own handwriting** (`real_test.py`): no `real_samples/` folder was present
when this was written, so no accuracy is reported. The script prints the number
as soon as the folder exists — see below.

**Page reading** (`page_eval.py`) on a real page — one 1054x1600 photo of
joined-up handwriting, 128 words, scored against a transcript of that page:
**23.16% character accuracy, 76.84% character error rate, 2.34% word-level exact
match**. That page is cursive, which this reader cannot handle; the numbers
measure the segmentation failure, not the character model. Details below.

## Project layout

```
app.py                        Streamlit app (upload or draw, top-3 predictions)
predict.py                    command line: one image -> top-3 characters
real_test.py                  accuracy on labelled real samples in real_samples/
page_read.py                  command line: a page of block capitals -> text
page_eval.py                  scores page_read.py against page_samples/page1.txt

hwr/config.py                 paths, seed, class order, normalisation constants
hwr/data.py                   EMNIST download, dataset verification, dataloaders
hwr/preprocess.py             any image/canvas -> the 28x28 tensor the model expects
hwr/model.py                  the CNN (884,190 parameters)
hwr/train.py                  training loop, checkpointing, history
hwr/evaluate.py               official test-set metrics, confusion matrix, per-class CSV
hwr/predict.py                the Predictor class used by every entry point
hwr/page.py                   segmentation and reading for the page reader

tools/crop_grid.py            cut a grid of letters out of a sheet photo into real_samples/
tools/check_page.py           word and character count for the page transcript

components/inkpad/index.html  the drawing pad used by the Streamlit app
requirements.txt
```

Everything that turns an image into a model input goes through
`hwr.preprocess.preprocess_image`. Training batches, `predict.py`, the app, the
real-sample test and the page reader all use it, so there is no second, slightly
different copy of the pipeline anywhere.

## Install

Python 3.10 or newer. The runs below were made with Python 3.12.2 on Windows 11,
CPU only, no GPU.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# CPU build of PyTorch (drop the index-url if you have a CUDA GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

Run every command from the repository root. On Windows the interpreter inside the
virtual environment is `.venv\Scripts\python.exe`; the commands below just say
`python`, which is what you get after activating it.

## Commands

```bash
# Download EMNIST ByClass once (~560 MB) and check labels, split sizes,
# pixel statistics and image orientation.
python -m hwr.data --verify

# Train. Writes models/best.pt, models/last.pt and artifacts/history.json.
python -m hwr.train --epochs 6 --batch-size 256 --lr 1e-3 --seed 42

# Evaluate the checkpoint on the official test split.
# Writes artifacts/metrics.json, confusion_matrix.png and per_class_metrics.csv.
python -m hwr.evaluate --checkpoint models/best.pt

# One image from the command line.
python predict.py path/to/character.png

# Streamlit app.
streamlit run app.py

# Accuracy on your own labelled samples.
python real_test.py

# Read a page of block capitals, and score it against its transcript.
python page_read.py page_samples/page1.png
python page_eval.py
```

Useful flags:

```bash
python -m hwr.train --limit-train 2048 --epochs 1     # quick pipeline check
python -m hwr.train --max-seconds 1800               # stop on a time budget, keep the checkpoint
python -m hwr.evaluate --out artifacts/metrics_debug.json
python predict.py character.png --top-k 5
python page_read.py page.png --details               # top-3 for every character
```

## Dataset

`hwr/data.py` downloads EMNIST ByClass through `torchvision.datasets.EMNIST` and
then checks the things that quietly ruin a run. The current report is in
`artifacts/dataset_report.json`, and every check passes:

| Check | Expected | Found |
| --- | --- | --- |
| class count | 62 | 62 |
| class order | `0-9A-Za-z` | matches the dataset's own `classes` list |
| train / test size | 697,932 / 116,323 | exact match with the published split |
| targets | 0-61, all classes present in both splits | yes |
| pixels | uint8 28x28 | min 0, max 255, ink covers 16.84% of pixels |
| orientation | upright | verified, see below |

NIST stores EMNIST images transposed (rotated 90 degrees) and torchvision returns
them unchanged. The fix is one transpose, but the check does not take that on
faith: it compares each digit class prototype against upright 8x8 NIST digit
prototypes from `sklearn.datasets.load_digits` under six candidate transforms.
The winning transform scores a mean correlation of 0.6457 against 0.2075 for the
stored layout, and that is the transpose `raw_arrays()` applies. The per-class
montage in `artifacts/dataset_samples.png` is a second, human-checkable
confirmation.

The official test split is loaded only by `hwr.evaluate`. Training and model
selection use a 5% stratified split carved out of the *training* split (seed 42),
so the test numbers above are first-touch numbers.

## Model and training

```
input 1x28x28
conv 3x3, 32 + batch norm + ReLU
conv 3x3, 32 + batch norm + ReLU
max pool -> 14x14
conv 3x3, 64 + batch norm + ReLU
conv 3x3, 64 + batch norm + ReLU
max pool -> 7x7
flatten, dropout 0.25, linear 256, ReLU, dropout 0.25, linear 62
```

884,190 trainable parameters. AdamW with lr 1e-3 and weight decay 1e-4, a cosine
learning-rate schedule, batch size 256, cross-entropy loss, and mild affine
augmentation (rotation ±8°, translation ±2 px, scale 0.9-1.1, one transform per
batch). On the CPU used here an epoch took roughly 11 minutes.

The run that produced the shipped checkpoint was started with `--epochs 6` but
stopped after epoch 3, about 34 minutes in. `artifacts/history.json` records the
three completed epochs (train accuracy 80.16%, 84.07%, 84.95%; validation
accuracy 85.48%, 85.88%, 85.72%), so `models/best.pt` is epoch 2 and
`models/last.pt` is epoch 3. The checkpoint was kept rather than retrained, since
it loads, evaluates and predicts correctly.

## Preprocessing

The pipeline mirrors the EMNIST convention and lives in `hwr/preprocess.py`:

1. convert to grayscale, flatten transparency onto a background chosen from the
   ink's luminance, and downscale anything larger than 1024 px,
2. detect polarity from the median and invert if the image is black on white,
3. Gaussian blur, then an Otsu threshold,
4. crop to the ink bounding box, scale the longer side to 20 px keeping the aspect
   ratio, paste into 28x28 and centre by centre of mass,
5. standardise with the EMNIST mean (0.1736) and standard deviation (0.3317).

Blank images, all-white or all-black images, images under 8 px, unsupported array
shapes and undecodable bytes raise `InvalidInputError` instead of producing a
random label. The app shows that message, and `predict.py` exits with status 2:

```
$ python predict.py blank.png
error: No handwriting detected. Draw a character or upload a clear image of a single character.
$ echo $?
2
```

An image holding more than one character is refused the same way, because it would
otherwise be squashed into one 28x28 blob and answered with a confident-looking
letter. The check counts separate ink marks (a single glyph has 1-3: a drawn `i`
has 2, `%` has 3); a page of writing has dozens.

```
$ python predict.py page_samples/page1.png
error: This image contains 13 separate marks, so it is not a single character. Upload one character, or run page_read.py to read a whole page.
$ echo $?
2
```

The app shows the same message in place of a prediction.

Black-on-white input is handled automatically, so a photo or a normal scan does
not need to be inverted by hand.

## Streamlit app

```bash
streamlit run app.py
```

* **Upload an image** — PNG, JPG, BMP or WEBP.
* **Draw a character** — the canvas component in `components/inkpad`, with Clear
  and Recognize.

Both show the predicted character, the top-3 classes with probabilities, and the
28x28 image the model actually saw. The sidebar reads the test metrics from
`artifacts/metrics.json` if it exists.

## Command-line prediction

```bash
python predict.py character.png
```

Real output for one image exported from the test split (`test_01.png`, a lowercase `a`):

```
image: test_images/test_01.png
1. 'a'	 95.74%
2. 'Q'	  2.36%
3. 'q'	  1.81%
```

## Getting samples out of a sheet photo

If you write one character per cell on a sheet of paper, `tools/crop_grid.py`
cuts the cells out for you. Photograph the whole sheet from above and count the
cells:

```bash
python tools/crop_grid.py sheet.jpg --rows 2 --cols 13
```

Cells are read left to right, top to bottom, and labelled in the order given by
`--letters` (default `a-z`), so a 2x13 sheet covers all 26 letters. The sheet is
straightened from its own outline (a perspective transform), thresholded, and
split into equal cells; each cell with ink is saved as
`real_samples/<letter>_<n>.png`. Cells with nothing in them are reported and
produce no file — nothing is invented. Check the result at
`artifacts/grid_preview.png`, a contact sheet that shows every cell with its
letter above it.

Useful options:

```bash
python tools/crop_grid.py sheet.jpg --rows 2 --cols 13 --letters ABCDEFGHIJKLMNOPQRSTUVWXYZ
python tools/crop_grid.py sheet.jpg --rows 4 --cols 7 --out my_samples --preview artifacts/my_preview.png
python tools/crop_grid.py sheet.jpg --rows 2 --cols 13 --inset 0.08   # trim more from each cell
```

If the sheet outline cannot be found, the script says so and uses the whole
image. Fix that by photographing the sheet against a plain, contrasting surface,
or by cropping the photo to the paper by hand first.

## Your own handwriting

Put your samples in `real_samples/`, one character per file, and label them by
filename: `a_1.png`, `a_2.png`, `K_3.jpg`, `0_2.png`. Anything before the first
underscore is used as the label; files whose prefix is not a single character in
`0-9A-Za-z` are listed as skipped. `tools/crop_grid.py` above writes this layout
for you.

```bash
python real_test.py
```

The script prints the overall accuracy, a per-letter table, and every wrong
prediction with its top-3 candidates, and writes `artifacts/real_test_metrics.json`.
This is reported separately from the EMNIST test accuracy, because these are your
own strokes and are not part of any EMNIST split.

If the folder is missing or empty the script says so and exits without a score:

```
$ python real_test.py
skipped: ...\real_samples does not exist, so no real-sample accuracy was computed.
```

## Page reader (experimental)

```bash
python page_read.py page_samples/page1.png
```

The page pipeline (`hwr/page.py`) is: grayscale, adaptive threshold, remove long
horizontal and vertical structures (ruled paper lines), find character-sized
contours with OpenCV, group them into lines by vertical position, split words
where the horizontal gap is wider than a glyph, sort everything in reading order,
and classify each crop through the same preprocessing and model as the app.

In page mode only, the upper and lower case probabilities of each letter are
summed and the uppercase letter is printed; digits stay as they are. The 62-class
model itself is untouched. Any character the merged prediction is less than 50%
sure about is printed as `?`. Punctuation is not supported. Add `--details` to
see the top-3 for every character.

To score the reader, put the page image and its transcript in `page_samples/`
as `page1.png` and `page1.txt`. Check the transcript first:

```bash
python tools/check_page.py
```

It prints the word count, the character count (with and without spaces) and the
number of lines, and warns if there are fewer than 100 words — worth aiming at
about 100 words of capital block letters written separately, since that is what
the reader expects. Then read the page and score it:

```bash
python page_read.py page_samples/page1.png
python page_eval.py
```

It reports character accuracy (1 − edit distance / length of the true text),
character error rate (edit distance / length), word-level exact match (words
reproduced exactly, aligned with `difflib`), and the 10 most common wrong
characters as true → predicted pairs. Both texts are whitespace-normalised before
comparison. Results go to `artifacts/page_metrics.json`.

This part is a demo, not a document scanner. It assumes neat block capitals with
a clear gap between letters.

Measured once, on a real page of joined-up handwriting (`page_samples/page1.png`,
1054x1600, 128 words) against its transcript:

| Metric | Value |
| --- | --- |
| Character accuracy | 23.16% |
| Character error rate | 76.84% |
| Word-level exact match | 2.34% |

It found 249 contours for a page of roughly 550 characters, and most of those
contours are whole words, so each word was classified as one character. The
characters it did read start and end correctly (`AS A STATE 0F`) but the page as
a whole is unreadable. On separated block capitals the same reader has not yet
been measured.

## Limitations

* **Look-alike characters cause most of the errors.** Size is normalised away
  before the model sees a glyph, so a lowercase letter whose uppercase form is a
  scaled copy is almost always read as the uppercase one. On the test split
  `c -> C` happens 426 times out of 432 true `c`, `m -> M` 452/464, `s -> S`
  413/437, `f -> F` 369/400, `u -> U` 456/482. In the other direction
  `l -> 1` is 1,779 of 2,535 true `l`, `0 -> O` 1,713 of 5,778, `O -> 0` 1,323
  of 4,156, `1 -> I` 715 and `I -> 1` 698. `l`, `c`, `m`, `o`, `s` therefore have
  a test F1 of 0.143 or lower even though overall accuracy is 85.81%. This is why
  macro F1 (0.7104) is much lower than accuracy.
* **Class imbalance.** ByClass has very uneven counts (2,468 training images for
  `K` against 38,374 for `1`), so rare letters are weaker.
* **Domain gap.** The model learned NIST's preprocessed 28x28 glyphs. Mouse
  drawings and phone photos are out of distribution; accuracy on them is lower
  than on the test split, and how much lower is exactly what `real_test.py`
  measures.
* **Truncated training run.** Three of six planned epochs, one seed, no
  hyperparameter search. More epochs would likely help the weak lowercase
  classes, but the test split was not used for tuning and was evaluated once.
* **The page reader is a demo.** It needs separated letters, roughly upright and
  similar in size. Joined or cursive writing fails: on the cursive test page in
  `page_samples/` it reached 23.16% character accuracy and 2.34% word-level exact
  match, because joined letters become word-sized contours. Dots and crosses that
  touch nothing (`i`, `j`, `=`) also become separate blobs, and multi-stroke
  letters written with gaps can be split or merged.
* **No real-handwriting number yet.** `real_test.py` exists and works, but the
  repository contains no `real_samples/` images, so no real-sample accuracy is
  claimed here.

## Artefacts

```
artifacts/metrics.json          test metrics (accuracy, F1, per class, confusion matrix)
artifacts/per_class_metrics.csv per-class precision/recall/F1/support
artifacts/confusion_matrix.png  counts and row-normalised confusion matrix
artifacts/history.json          training history and config
artifacts/dataset_report.json   dataset verification report
artifacts/dataset_samples.png   sample montage, one row per class
```

`artifacts/metrics_smoke.json` is an earlier 2,000-image debug run and is kept
only as a historical record; the numbers in this README come from
`artifacts/metrics.json`.

The EMNIST download (`data/`), the checkpoints (`models/`, about 10 MB each),
`real_samples/`, `page_samples/` and the exported test images (`test_images/`) are
not committed; see `.gitignore`.
