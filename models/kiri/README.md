# Kiri-OCR, fine-tuned

Registry key `kiri`. Owner: Kiri. Fine-tuned from the public `mrrtmob/kiri-ocr` model (base commit in `training_results/__huggingface_repos__.json`): transformer encoder (6 layers, width 384) with a CTC head and an autoregressive decoder, 48 × 640 grayscale input, beam-search decoding. Architecture and decoding come from the `kiri-ocr` package.

## Results (our dataset, one line at a time)
| split | CER | WER (space-split) | source |
|---|---|---|---|
| val  | 10.08% | 57.34% | `python -m khmer_ocr.evaluate --model kiri --split val` → `results/scores_val.csv` |
| test | 13.30% | 65.32% | recorded by the training notebook, `training_results/test_results.csv` (beam) |

Speed: about 0.65 s per line on a laptop CPU (beam search is slow); the CTC-only decode is much faster but less accurate.

## Setup
```bash
pip install -r requirements.txt
pip install --no-deps kiri-ocr==0.2.15        # --no-deps as in the notebooks, so torch is not replaced
pip install -r models/kiri/requirements.txt
```
Weights go in `models/kiri/weights/` (not committed): `model.safetensors` (91 MB), `model_meta.json`, `vocab.json`. Override with `KIRI_DIR`.
**HF weights link: _add here_.**

## Train
Notebooks in `notebooks/`: `kiri_01_eda`, `kiri_02_zero_shot_baseline`, `kiri_03_finetune_kaggle` (Kaggle GPU), `kiri_04_evaluate`. Hyperparameters: `training_results/config.json` (60 epochs, batch 32, encoder LR 1e-4, head LR 3e-4, CTC and decoder loss weights 0.5, seed 42).
Training also used three extra public handwriting sets after de-duplication against our val/test (counts in `training_results/data_counts.csv`); the class training lines were repeated twice per epoch.
The notebooks still contain their original Kaggle paths; edit their first cells before re-running.

## Files
`recognizer.py` implements `Recognizer` · `weights/` · `training_results/` (curves, history, val/test scores and predictions of the training run).
