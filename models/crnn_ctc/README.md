---
datasets:
- Thareah/khmer-handwriting
- SoyVitou/khmer-handwritten-dataset-4.2k
language:
- km
pipeline_tag: image-to-text
metrics:
- cer
tags:
- ocr
- khmer
- handwriting
- crnn
- ctc
---

# CRNN + CTC for Khmer handwriting

A small CNN (7 conv blocks) → 2-layer bidirectional LSTM → CTC model, trained **from scratch** on handwritten Khmer lines from the CADT Computer Vision course. 64 px high grayscale input, about 5 M parameters, 192 characters. Decoded with CTC prefix beam search and a 6-gram character language model. It reads **one text line at a time**.

## Results
| split | CER | WER (khmercut words) |
|---|---:|---:|
| val  | 6.65% | 19.94% |
| test | 5.96% | 20.66% |

Without the language model (greedy decoding) val CER was 8.65%. WER depends on the word segmenter. Space-split WER on val was 51.59%.

## Usage
```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("nhaZzz/khmer-crnn-ctc", "best.pt")   # then: export CRNN_DIR=<folder>
```
`best.pt` holds the state dict, the character list and the image height. The model code is in the project repo: [https://github.com/Nhaaa4/Khmer-Handwritten-OCR](https://github.com/Nhaaa4/Khmer-Handwritten-OCR) (`models/crnn_ctc/recognizer.py`). Load with `torch.load(path, weights_only=True)`.

## Training
From scratch on Kaggle, no pretraining. The language model was built from the class training lines plus three extra public handwriting sets.

## Training data
Class dataset: 1,606 train, 194 val and 217 test lines. Three public handwriting sets were added to **training only**, after removing copies and anything that looks like a class val or test image:

| Dataset | Source | Licence | Lines used |
|---|---|---|---:|
| Thareah Khmer handwriting | [`Thareah/khmer-handwriting`](https://huggingface.co/datasets/Thareah/khmer-handwriting) | MIT | 2,813 |
| SoyVitou Khmer handwritten 4.2k | [`SoyVitou/khmer-handwritten-dataset-4.2k`](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | MIT | 3,365 |
| LaySopanha Khmer handwritten | [`LaySopanha/Khmer-Handwritten-Dataset`](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) | CC BY 4.0 | 3,882 |

Thanks to the authors of these datasets.

## Files
`best.pt` weights.

## Limitations
- Single text lines only.
- Small training set of student handwriting. Expect higher error on other writers.

## Acknowledgements
Thanks to the authors of the Thareah, SoyVitou and LaySopanha datasets, and to the CADT Computer Vision course and the students who wrote and labelled our class dataset. Our baseline comparison follows the [Netra-OCR](https://huggingface.co/Darayut/khmer-text-recognition) work by Darayut.
