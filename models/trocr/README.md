# TrOCR (fine-tuned)

Registry key `trocr`. **Status: ready** (weights are local only, see below).

## Approach
`VisionEncoderDecoderModel`: a ViT encoder (12 layers, width 768, 384 x 384 input, patch 16) and a 12-layer Transformer text decoder (width 1024, 16 heads, vocabulary 50,414 byte-level BPE tokens). The line image is resized to 384 x 384 by `TrOCRProcessor` and the text is written token by token. Reading uses beam search (4 beams, at most 128 tokens).

## Training (`notebooks/trocr_finetune_kaggle.ipynb`)
- **Start**: `kcsheang/khmerclipper-trocr-khmer` (Hugging Face, MIT), a `microsoft/trocr-base-printed` model already fine-tuned on Khmer + English lines. Its card lists many printed/synthetic Khmer sets plus two of our extra handwriting sets (Thareah, SoyVitou 4.2k), but not the class data.
- **Data**: only the class train split (1,606 lines). The three public sets were **not** used. Validation selects the checkpoint, test is not touched.
- **Settings**: AdamW, learning rate 5e-6, linear decay, weight decay 0.01, batch 8 x 2 accumulation (on 2 x T4, 51 steps/epoch), bf16, 505 warm-up steps, up to 50 epochs, early stopping patience 5, seed 42, label length 128 tokens, no augmentation.
- **Run**: stopped after 24 epochs (about 2 h, 7,081 s). Best validation CER 9.89% at epoch 19 (checkpoint-969). The notebook's final validation check printed 10.58%, and the checkpoint reload warned about missing encoder keys, so the saved weights may not be exactly epoch 19.
- **Our scores** (`khmer_ocr.evaluate`, beam 4): val CER 10.48%, test CER 11.37%.

## Weights
Not committed (`*.safetensors` is ignored). Put the files from `khmer_trocr_model.zip` (`kaggle/working/trocr-khmer-finetuned/`) in `models/trocr/weights/` or set `TROCR_DIR`. Upload to Hugging Face and add the link here.

## Run
```
pip install -r models/trocr/requirements.txt
python -m khmer_ocr.evaluate --model trocr --split val
```
