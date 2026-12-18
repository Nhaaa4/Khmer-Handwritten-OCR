# SVTRv2 (CTC), fine-tuned

Registry key `svtrv2`. **Pretrained, then fine-tuned**: it starts from the pretrained OpenOCR SVTRv2 checkpoint and is fine-tuned on the class dataset (`selected: svtrv2_pretrained_finetune`, best epoch 76). CTC decoding, 201-symbol Khmer vocabulary (index 0 = blank), grayscale input of height 48, about 19.3 M parameters.

## Results (our dataset, one line at a time)
| split | CER | WER (space-split) | exact lines | source |
|---|---|---|---|---|
| val  | 8.79% | 57.54% | n/a | `python -m khmer_ocr.evaluate --model svtrv2 --split val` → `results/scores_val.csv` |
| test | 10.65% | 68.79% | 18.9% | recorded by the training notebook, `weights/metrics.json` (`test_batch_size_1`) |

The notebook also logged batched scoring (val CER 8.65%, test CER 10.55%). Batching pads lines to a common width, so batch-1 numbers (used by `evaluate` and the demo) are the reference. Zero-shot (pretrained, no fine-tuning) val CER was 99.5%.

## Setup
```bash
pip install -r requirements.txt -r models/svtrv2/requirements.txt
git clone https://github.com/Topdu/OpenOCR models/svtrv2/OpenOCR
git -C models/svtrv2/OpenOCR checkout 7573a6a7527deae9012a7e0721ecc6f0fb5c3a61   # commit used for training
```
Weights go in `models/svtrv2/weights/` (not committed): `model_state_dict.pt` plus the small `vocab.json`, `preprocess.json`, `architecture.yaml`, `train_config.json`, `metrics.json`, `weight_origin.csv`.
**HF weights link: _add here_.** Override locations with `SVTRV2_DIR` and `OPENOCR_DIR`.

## Use
```bash
python -m khmer_ocr.evaluate --model svtrv2 --split val     # scores the whole split
python models/svtrv2/predict.py my_line.png                 # one image or folder; one LINE per image
```

## Train
`notebooks/svtrv2_train_kaggle.ipynb` (Kaggle GPU). Hyperparameters are in `weights/train_config.json`.
`training_run/` holds the logs, plots, ONNX export and best checkpoint of that run (not committed).
Note: both svtrv2 notebooks still contain their original Kaggle paths; edit the paths in their first cells before re-running.

## Files
`recognizer.py` implements `Recognizer` (used by evaluate and the app) · `predict.py` + `khmer_svtrv2_infer.py` standalone command line.
