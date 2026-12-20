# docTR CRNN-VGG16-BN (from scratch)

Registry key `doctr`. **Status: ready** (weights are local only, see below).

## Approach
`doctr.models.crnn_vgg16_bn`: VGG16-BN feature extractor, BiLSTM, CTC loss, greedy CTC decoding. The line is turned to grayscale, auto-contrasted (1% cutoff), resized to height 32 with the aspect ratio kept (width clipped to 32..736), copied to 3 channels and normalised. Text is normalised to NFC, zero-width characters removed, spaces collapsed.

## Training (`training_results/`, `notebooks/doctr_khmer_from_scratch_kaggle.ipynb` (original, with outputs), run on a Kaggle T4)
- **Data**: 12,614 verified Khmer lines = class train split (1,606) + Laysopanha (4,189, short words/lines) + SoyVitou (4,202) + Thareah (2,891). Dropped and unannotated samples are listed in `dropped_samples.csv` and `needs_annotation.csv`; per-source counts are in `dataset_summary.csv`. The class val and test splits were not used for training.
- **Settings**: AdamW, one-cycle cosine schedule (10% warm-up), learning rate 1e-3, weight decay 1e-4, gradient clip 5, batch 32, up to 60 epochs, early stopping patience 10, seed 42, light augmentation (rotation, shear, scale, brightness/contrast, blur, noise). See `training_config.json`.
- **Run**: 60 epochs, about 56 min. Best validation CER at epoch 57.
- **Also tried**: the same architecture starting from docTR's pretrained weights. It was clearly worse (val CER 35.3%, test 40.5%), so only the from-scratch model is wired into the demo.

## Scores (re-scored with `khmer_ocr.metrics`, they match the notebook)
| split | n | CER | WER | CER khmer | CER mixed |
|---|---|---|---|---|---|
| val | 194 | 15.96% | 75.40% | 15.90% | n/a |
| test | 217 | 19.96% | 83.82% | 19.99% | 17.14% |

Predictions: `results/predictions/doctr_val.csv`, `doctr_test.csv`. Note: these two CSVs come from the notebook's own run (`training_results/predictions.csv`), not from `python -m khmer_ocr.evaluate`, because the class data was not on this machine.

## Weights
Not committed (`*.pth` is ignored). `weights/doctr_scratch_best.pth` (63 MB) holds the model state, vocabulary, `max_length` and preprocessing. Put it in `models/doctr/weights/` or set `DOCTR_DIR`. Upload to Hugging Face and add the link here (TODO).

## Run
```
pip install -r models/doctr/requirements.txt
python -m khmer_ocr.evaluate --model doctr --split val
```
