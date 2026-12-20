---
license: apache-2.0
datasets:
- Thareah/khmer-handwriting
- SoyVitou/khmer-handwritten-dataset-4.2k
- mrrtmob/khmer_english_ocr_image_line
language:
- km
library_name: kiri-ocr
pipeline_tag: image-to-text
base_model: mrrtmob/kiri-ocr
metrics:
- cer
tags:
- ocr
- khmer
- handwriting
- text-recognition
---

# Kiri-OCR fine-tuned on Khmer handwriting

[`mrrtmob/kiri-ocr`](https://huggingface.co/mrrtmob/kiri-ocr) fine-tuned on handwritten Khmer text lines from the CADT Computer Vision course. It is a transformer encoder (6 layers, width 384) with a CTC head and an autoregressive decoder, 48 × 640 grayscale input and beam-search decoding. The model reads **one text line at a time**.

## Results
Character error rate (CER, lower is better) on our line dataset, one line per image.

| split | CER | WER (space-split) |
|---|---:|---:|
| val  | 10.08% | 57.34% |
| test | 13.30% | 65.32% |

About 0.65 s per line on a laptop CPU with beam search. CTC-only decoding is much faster but less accurate.

## Usage
```python
from huggingface_hub import snapshot_download
weights = snapshot_download("nhaZzz/kiriocr-handwriting")   # then: export KIRI_DIR=<weights>
```
The recognizer class (`models/kiri/recognizer.py`) is in the project repo: [https://github.com/Nhaaa4/Khmer-Handwritten-OCR](https://github.com/Nhaaa4/Khmer-Handwritten-OCR). It needs `pip install --no-deps kiri-ocr==0.2.15` plus `torch`, `opencv-python-headless`, `safetensors`, `regex`.

## Training
Fine-tuned for 60 epochs on Kaggle (batch 32, encoder LR 1e-4, head LR 3e-4, CTC and decoder loss weights 0.5, seed 42). The class training lines were repeated twice per epoch. The three public handwriting sets below were added after de-duplication.

## Training data
Class dataset: 1,606 train, 194 val and 217 test lines. Three public handwriting sets were added to **training only**, after removing copies and anything that looks like a class val or test image:

| Dataset | Source | Licence | Lines used |
|---|---|---|---:|
| Thareah Khmer handwriting | [`Thareah/khmer-handwriting`](https://huggingface.co/datasets/Thareah/khmer-handwriting) | MIT | 2,813 |
| SoyVitou Khmer handwritten 4.2k | [`SoyVitou/khmer-handwritten-dataset-4.2k`](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | MIT | 3,365 |
| LaySopanha Khmer handwritten | [`LaySopanha/Khmer-Handwritten-Dataset`](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) | CC BY 4.0 | 3,882 |

Thanks to the authors of these datasets.
The base model was trained on `mrrtmob/km_en_image_line` and `mrrtmob/khmer_english_ocr_image_line`.

## Files
`model.safetensors` weights · `model_meta.json` configuration · `vocab.json` character vocabulary.

## Limitations
- Single text lines only, with no layout analysis.
- Trained on a small set of student handwriting. Expect higher error on other writers, scans or photos.

## License and attribution
Released under the **Apache License 2.0**, the same licence as the base model.
- Base model: [`mrrtmob/kiri-ocr`](https://huggingface.co/mrrtmob/kiri-ocr) (Apache-2.0), commit `3a3819874ad67a3a9624d5d994c46649060d7dc9`.
- **Changes:** the weights were fine-tuned by us on Khmer handwritten lines. The architecture and the `kiri-ocr` package are unchanged.
- Provided "as is", without warranty.

## Acknowledgements
This model exists thanks to **Kiri OCR** by [mrrtmob](https://huggingface.co/mrrtmob) ([`mrrtmob/kiri-ocr`](https://huggingface.co/mrrtmob/kiri-ocr), [GitHub](https://github.com/mrrtmob/kiri-ocr), [PyPI](https://pypi.org/project/kiri-ocr)), which provided the architecture, the `kiri-ocr` package and the pretrained weights. We also thank the authors of the Thareah, SoyVitou and LaySopanha datasets, and the CADT Computer Vision course and the students who wrote and labelled our class dataset.
