---
license: mit
language:
- km
library_name: doctr
pipeline_tag: image-to-text
metrics:
- cer
tags:
- ocr
- doctr
- crnn
- khmer
- handwriting
---

# docTR CRNN-VGG16-BN (from scratch)

Khmer handwritten text-line recognition from the CADT Computer Vision course. The model reads **one text line at a time**. Code: the project's GitHub repository, model folder `models/doctr`, registry key `doctr`.

## Approach
`doctr.models.crnn_vgg16_bn`: VGG16-BN feature extractor, BiLSTM, CTC loss, greedy CTC decoding. The line is turned to grayscale, auto-contrasted (1% cutoff), resized to height **64** with the aspect ratio kept (width clipped to 32..1280), padded with white on the right to a multiple of 4, copied to 3 channels and normalised. The model is built with `input_shape=(3, 64, 128)` and `max_length=166`. Text is normalised to NFC, zero-width characters removed, spaces collapsed. The recognizer reads all of these settings from the checkpoint.

## Training (`training_results/`, run on a Kaggle T4)
- **Data**: 12,614 verified Khmer lines = class train split (1,606) + Laysopanha (3,915, short words/lines) + SoyVitou (4,202) + Thareah (2,891). No sample was dropped (`dropped_samples.csv` is empty); `needs_annotation.csv` lists the Laysopanha images that have no label row (274 of 4,189), which were not used; per-source counts are in `dataset_summary.csv`. The class val and test splits were not used for training.
- **Settings**: AdamW, one-cycle cosine schedule (10% warm-up), learning rate 1e-3, weight decay 1e-4, gradient clip 5, batch 32, up to 80 epochs, early stopping patience 12, seed 42, light augmentation (rotation, shear, scale, brightness/contrast, blur, noise). See `training_config.json`.
- **Run**: 66 epochs, about 3.8 h. Best validation CER at epoch 54 (9.90% in the notebook).
- **Also tried**: the same architecture starting from docTR's pretrained weights (val CER 13.17%, test 15.93%, greedy). It was worse, so only the from-scratch model is wired into the demo.
- **Also in the export, not used by the demo**: greedy decoding is what the demo runs. The notebook also scored a beam search with a character 5-gram language model (alpha 0.6, beta 2.0, trained on the training labels only): val CER 7.26%, test 8.27%. See `metrics.json` / `model_comparison.csv`.
- The notebook `notebooks/doctr_khmer_from_scratch_kaggle.ipynb` is from the earlier 32 px run, not from this one.

## Scores (greedy, single-image inference, scored with `khmer_ocr.metrics`)
| split | n | CER | WER | CER khmer | CER mixed |
|---|---|---|---|---|---|
| val | 194 | 10.00% | 63.69% | 9.96% | n/a |
| test | 217 | 11.79% | 73.99% | 11.75% | 15.71% |

The notebook reports 9.90% (val) and 11.89% (test) because it decodes in batches padded to the widest line; this model is slightly sensitive to that padding. The numbers above come from `python -m khmer_ocr.evaluate`, one image at a time, like the demo. Predictions: `results/predictions/doctr_val.csv`, `doctr_test.csv`.

## Weights
`doctr_scratch_best.pth` (63 MB, the 64 px run) holds the model state, vocabulary, `max_length` and preprocessing. `preprocess.json` and `vocab.json` are copies of the settings stored in the checkpoint. The project's `khmer_ocr.hub` downloads them automatically into `models/doctr/weights/` (or `DOCTR_DIR`).

## Run
```
pip install -r requirements.txt
python -m khmer_ocr.evaluate --model doctr --split val
```
