# CRNN + CTC

Registry key `crnn`. Owner: member 3. **Trained from scratch** (random initial weights, no pretraining; the notebook also adds three extra public handwriting sets). A small CNN (7 conv blocks) → 2-layer bidirectional LSTM → CTC, 64 px high grayscale input, about 5 M parameters, 192 characters. Decoded with CTC prefix beam search and a 6-gram character language model (alpha 0.5, beta 2.0, picked on validation).

## Results (our dataset, one line at a time)
| split | CER | WER | source |
|---|---|---|---|
| val  | 6.85% | 51.59% (space-split) | `python -m khmer_ocr.evaluate --model crnn --split val` → `results/scores_val.csv` |
| val  | 6.65% | 19.94% (khmercut words) | recorded in `training_results/results.json` |
| test | 5.96% | 20.66% (khmercut words) | recorded in `training_results/results.json` |

Two differences explain why the recorded and re-run validation numbers differ:
- **Language model:** the notebook built it from the class training lines plus three extra public datasets. Those are not in this repo, so here it is built from `data/train` only (6.85% instead of 6.65%). Without `data/train` the model falls back to greedy decoding and its demo name says so (greedy val CER was 8.65%).
- **WER:** the notebook segmented Khmer words with `khmercut`; our `evaluate` splits on spaces for every model, so WER values are not comparable between those two columns.

## Setup
```bash
pip install -r requirements.txt -r models/crnn_ctc/requirements.txt
```
Weights: `models/crnn_ctc/weights/best.pt` (not committed; override with `CRNN_DIR`). **HF weights link: _add here_.**
The forward pass runs with oneDNN switched off, because it crashes on some CPUs (Apple Silicon) with "could not create a primitive"; results are identical.

## Train
`notebooks/crnn_ctc_train_kaggle.ipynb` (Kaggle GPU; needs the class dataset as a private Kaggle dataset and internet for the extra data). Log, curves and predictions of the run: `training_results/`; the teammate's note: `training_results/teammate_README.txt`.
The notebook also contains a re-implementation of the Netra-OCR architecture used for its baseline comparison (not wired into this repo).

## Files
`recognizer.py` implements `Recognizer` (architecture, preprocessing, beam search all in this one file).
