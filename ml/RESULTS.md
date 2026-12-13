# Dot model results (12 Dec 2026)

Model: `android/app/src/main/assets/braille_dots.tflite`, 344,441 parameters, 1.3 MB (float32).
Trained only on synthetic pages from `braille_dots/synth.py`: 20,000 pages, 10,000 steps at
batch 16 on 224 px crops, AdamW with cosine decay from 2e-3, on a 4-core CPU (68 minutes).
The TFLite file matches the Keras model to within 1.2e-5.

## Accuracy

Cells are matched one to one; a match needs the centres closer than half a cell width.
**Character F1** also needs all 6 dots right, so it is the number that matters for reading.
**Pattern accuracy** is the share of found cells whose 6 dots are all right.

| Test set | Images | Cells | Precision | Recall | F1 | Pattern accuracy | Character F1 |
|---|---|---|---|---|---|---|---|
| Synthetic pages (held out) | 300 | 10,406 | 0.82 | 0.94 | 0.88 | 0.81 | 0.71 |
| Real photos: AngelinaDataset "uploaded" test set, auto scale | 50 | 13,013 | 0.80 | 0.84 | 0.82 | 0.90 | 0.73 |
| Real photos: Angelina book pages (validation), auto scale | 43 | 13,286 | 0.58 | 0.91 | 0.71 | 0.79 | 0.56 |
| Real photos: Angelina handwritten pages (validation), auto scale | 6 | 1,413 | 0.98 | 0.92 | 0.95 | 0.98 | 0.93 |
| Shivansh's A to Z learning sheet (one photo) | 1 | 26 | | | | | 1 of 26 letters read |

"Auto scale" is the app's rule: run once, then resize so cells are about 34 px tall.
Native scale and the best possible ("oracle") scale give similar numbers; see the full table
below.

What the numbers say:

- On real Braille book photos the model finds most cells and reads 79-98% of the ones it finds
  correctly, without ever seeing a real photo in training.
- Two-sided book pages are the weak spot: precision 0.58, because it also picks up the dimples
  of dots embossed from the back.
- **It does not work yet on the A to Z learning sheet.** Those dots are small, faint and on
  stickers next to handwritten letters, and the model mistakes the ink letters for cells. This
  is the clearest next step: photos like that sheet need to be in the training data.

AngelinaDataset has no published licence, so it was used only for this measurement. It is not
in this repo and the model was not trained on it. The pages are mostly Russian Braille, but
the model reads dot patterns, which don't depend on the language.

## Full table

| set | mode | images | GT cells | precision | recall | f1 | pattern accuracy | char f1 | median height ratio | mean scale |
|---|---|---|---|---|---|---|---|---|---|---|
| synthetic | - | 300 | 10406 | 0.821 | 0.942 | 0.877 | 0.806 | 0.707 | 1.005 | - |
| books_val | native | 43 | 13286 | 0.582 | 0.899 | 0.707 | 0.786 | 0.556 | 1.043 | 1.00 |
| books_val | oracle | 43 | 13286 | 0.580 | 0.900 | 0.706 | 0.785 | 0.554 | 1.044 | 1.01 |
| books_val | auto | 43 | 13286 | 0.582 | 0.908 | 0.709 | 0.788 | 0.559 | 1.042 | 0.97 |
| handwritten_val | native | 6 | 1413 | 0.967 | 0.798 | 0.874 | 0.975 | 0.853 | 1.033 | 1.00 |
| handwritten_val | oracle | 6 | 1413 | 0.981 | 0.884 | 0.930 | 0.973 | 0.905 | 1.019 | 0.84 |
| handwritten_val | auto | 6 | 1413 | 0.977 | 0.919 | 0.947 | 0.977 | 0.926 | 1.018 | 0.82 |
| uploaded_test | native | 50 | 13013 | 0.786 | 0.758 | 0.772 | 0.884 | 0.682 | 1.137 | 1.00 |
| uploaded_test | oracle | 50 | 13013 | 0.780 | 0.785 | 0.783 | 0.895 | 0.701 | 1.137 | 0.99 |
| uploaded_test | auto | 50 | 13013 | 0.798 | 0.839 | 0.818 | 0.895 | 0.732 | 1.130 | 0.88 |

## Speed (measured on the training computer, not a phone)

| What | Time |
|---|---|
| TFLite, one 320 x 320 tile, 4 threads | 2.9 ms |
| TFLite, one 320 x 320 tile, 1 thread | 7.8 ms |

A 960 x 1280 camera frame needs about 20 tiles at scale 1.0. Phone speed is not measured yet.

## Reproduce

```bash
cd ml
pip install -r requirements.txt
python -m pytest tests -q
python scripts/train.py --shards-dir /tmp/shards --make-shards 20 --shard-size 1000 --val-size 300 \
    --steps 10000 --batch 16 --lr 2e-3 --warmup 500 --eval-every 1000 --eval-samples 200 --out-dir /tmp/run1
python scripts/export_tflite.py --model /tmp/run1/best.keras --out ../android/app/src/main/assets/braille_dots.tflite \
    --verify-shard /tmp/shards/val.npz --golden-raw /tmp/golden.f32 --golden-json /tmp/golden.json
python scripts/make_kotlin_golden.py /tmp/golden.f32 /tmp/golden.json ../android/core/src/test/resources/golden
# real-photo evaluation needs a separate clone of AngelinaDataset:
python scripts/evaluate.py --model ../android/app/src/main/assets/braille_dots.tflite --out-dir /tmp/eval \
    --synth-shard /tmp/shards/val.npz --angelina-root /path/to/AngelinaDataset
# try the model on any photo:
python scripts/read_photo.py --model ../android/app/src/main/assets/braille_dots.tflite --image my_photo.jpg --out read.png
```
