---
license: mit
language:
- km
library_name: transformers
pipeline_tag: image-to-text
base_model: kcsheang/khmerclipper-trocr-khmer
metrics:
- cer
tags:
- ocr
- trocr
- khmer
- handwriting
- vision-encoder-decoder
---

# TrOCR fine-tuned on Khmer handwriting

[`kcsheang/khmerclipper-trocr-khmer`](https://huggingface.co/kcsheang/khmerclipper-trocr-khmer) fine-tuned on handwritten Khmer text lines from the CADT Computer Vision course. It is a `VisionEncoderDecoderModel`: a ViT encoder (12 layers, width 768, 384 × 384 input, patch size 16) and a 12-layer Transformer text decoder (width 1024, 16 heads, 50,414 byte-level BPE tokens). The model reads **one text line at a time**.

## Results
Character error rate (CER, lower is better) on our line dataset, beam search with 4 beams.

| split | CER |
|---|---:|
| val  | 10.48% |
| test | 11.37% |

Inside the training notebook, the best validation CER was 9.89% (epoch 19). Its final validation check printed 10.58%, and the checkpoint reload warned about missing encoder keys, so the saved weights may not be exactly the epoch-19 checkpoint. The numbers in the table come from our separate evaluation of the saved weights.

## Usage
```python
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image

repo = "nhaZzz/khmer-trocr"
processor = TrOCRProcessor.from_pretrained(repo)
model = VisionEncoderDecoderModel.from_pretrained(repo).eval()

image = Image.open("line.png").convert("RGB")      # one line of text
pixel_values = processor(images=image, return_tensors="pt").pixel_values
ids = model.generate(pixel_values, num_beams=4, max_length=128)
print(processor.batch_decode(ids, skip_special_tokens=True)[0])
```
The recognizer used in our demo is in the project repo: [https://github.com/Nhaaa4/Khmer-Handwritten-OCR](https://github.com/Nhaaa4/Khmer-Handwritten-OCR) (`models/trocr/recognizer.py`).

## Training
Fine-tuned with `Seq2SeqTrainer` (notebook `trocr_finetune_kaggle.ipynb`) on two T4 GPUs:
- AdamW, learning rate 5e-6 with linear decay, weight decay 0.01
- batch size 8 × 2 gradient accumulation (51 steps per epoch), bf16
- 505 warm-up steps, up to 50 epochs, early stopping with patience 5, seed 42
- labels capped at 128 tokens, no data augmentation
- the checkpoint was selected by validation CER, and the test split was not used for selection

The run stopped after 24 epochs (about 2 hours). The Khmer tokenizer of the base model was kept unchanged.

## Training data
Class dataset only: 1,606 train lines. The three public handwriting sets used for our other models were **not** used here. The base model was trained by its authors on many printed and synthetic Khmer sets, plus two public handwriting sets (Thareah and SoyVitou 4.2k). The full list is on the [base model card](https://huggingface.co/kcsheang/khmerclipper-trocr-khmer). The base card does not list our class data.

## Files
`model.safetensors` weights · `config.json` and `generation_config.json` · `preprocessor_config.json` · `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `added_tokens.json`, `special_tokens_map.json`. The tokenizer and processor files are unchanged from the base model.

## Limitations
- Single text lines only, with no layout analysis.
- Trained on a small set of student handwriting. Expect higher error on other writers, scans or photos.
- Decoding is slow compared with the CTC models, because text is written token by token.

## License and attribution
Released under the **MIT License**, the same licence as the base models.
- Base model: [`kcsheang/khmerclipper-trocr-khmer`](https://huggingface.co/kcsheang/khmerclipper-trocr-khmer) (MIT) by kcsheang, from the [KhmerClipper](https://github.com/KimChengSHEANG/khmerclipper) project.
- It descends from [`microsoft/trocr-base-printed`](https://huggingface.co/microsoft/trocr-base-printed) (MIT). Reference: Li et al., "TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models".
- **Changes:** fine-tuned by us on Khmer handwritten lines. The architecture and tokenizer are unchanged.
- Provided "as is", without warranty.

## Acknowledgements
Thanks to kcsheang and the KhmerClipper project for the Khmer TrOCR model this work builds on, to Microsoft for TrOCR, to the authors of the public datasets the base model was trained on, and to the CADT Computer Vision course and the students who wrote and labelled our class dataset.
