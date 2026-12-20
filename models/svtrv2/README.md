---
license: apache-2.0
datasets:
- Thareah/khmer-handwriting
- SoyVitou/khmer-handwritten-dataset-4.2k
language:
- km
pipeline_tag: image-to-text
base_model: Topdu/OpenOCR
metrics:
- cer
tags:
- ocr
- khmer
- handwriting
- svtrv2
- ctc
---

# SVTRv2 (CTC) fine-tuned on Khmer handwriting

The OpenOCR SVTRv2 recognizer, started from its pretrained checkpoint and fine-tuned on handwritten Khmer lines from the CADT Computer Vision course. CTC decoding, 201-symbol Khmer vocabulary (index 0 = blank), grayscale input of height 48, about 19.3 M parameters. It reads **one text line at a time**.

## Results
CER, lower is better, one line per image (batch size 1).

| split | CER | WER (space-split) | exact lines |
|---|---:|---:|---:|
| val  | 8.79% | 57.54% | n/a |
| test | 10.65% | 68.79% | 18.9% |

Batched scoring gave val CER 8.65% and test CER 10.55%. Padding changes the numbers slightly, so batch-1 is the reference. Zero-shot (no fine-tuning) val CER was 99.5%.

## Usage
```python
from huggingface_hub import snapshot_download
weights = snapshot_download("nhaZzz/khmer-svtrv2")   # then: export SVTRV2_DIR=<weights>
```
Inference code is in the project repo: [https://github.com/Nhaaa4/Khmer-Handwritten-OCR](https://github.com/Nhaaa4/Khmer-Handwritten-OCR) (`models/svtrv2/predict.py`). It needs the OpenOCR code:
```bash
git clone https://github.com/Topdu/OpenOCR
git -C OpenOCR checkout 7573a6a7527deae9012a7e0721ecc6f0fb5c3a61
```

## Training
Layer-wise fine-tuning from the pretrained checkpoint, best epoch 76 of up to 80, with progressive unfreezing. All settings are in `train_config.json`. `weight_origin.csv` shows which layers came from the checkpoint and which are new (the head).

## Training data
Class dataset: 1,606 train, 194 val and 217 test lines. Three public handwriting sets were added to **training only**. The training notebook checked them for copies of, and near-duplicates of, class val and test images (none found).

| Dataset | Source | Licence | Labelled rows |
|---|---|---|---:|
| Thareah Khmer handwriting | [`Thareah/khmer-handwriting`](https://huggingface.co/datasets/Thareah/khmer-handwriting) | MIT | 2,891 |
| SoyVitou Khmer handwritten 4.2k | [`SoyVitou/khmer-handwritten-dataset-4.2k`](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) | MIT | 4,202 |
| LaySopanha Khmer handwritten | [`LaySopanha/Khmer-Handwritten-Dataset`](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) | CC BY 4.0 | 3,915 |

Row counts are before the notebook's text cleaning, so the number of lines actually trained on is slightly lower. Thanks to the authors of these datasets.

## Files
`model_state_dict.pt` weights · `architecture.yaml` model definition · `preprocess.json` · `vocab.json` · `train_config.json` · `metrics.json` · `weight_origin.csv`.

## Limitations
- Single text lines only.
- Small training set of student handwriting. Expect higher error on other writers.

## License and attribution
Released under the **Apache License 2.0**, the same licence as OpenOCR.
- Architecture and starting checkpoint: SVTRv2 from [OpenOCR](https://github.com/Topdu/OpenOCR) (Apache-2.0). Reference: Du et al., "SVTRv2: CTC Beats Encoder-Decoder Models in Scene Text Recognition".
- **Changes:** fine-tuned by us on Khmer handwritten lines, with a new 201-symbol Khmer head.
- The OpenOCR code is not included. Provided "as is", without warranty.

## Acknowledgements
Thanks to the [OpenOCR](https://github.com/Topdu/OpenOCR) team for SVTRv2 and its pretrained checkpoint, to the authors of the Thareah, SoyVitou and LaySopanha datasets, and to the CADT Computer Vision course and the students who wrote and labelled our class dataset. The Khmer OCR baselines [Kiri-OCR](https://huggingface.co/mrrtmob/kiri-ocr) by mrrtmob and [Netra-OCR](https://huggingface.co/Darayut/khmer-text-recognition) by Darayut shaped our comparisons.
