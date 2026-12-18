# Netra-OCR: pretrained baseline

Registry key `netra`. **Pretrained, used exactly as published, never trained or tuned on our data** (zero-shot). It exists to show how much the models trained for this project improve over a ready-made one. It was trained on printed Khmer, so the very high error on handwriting is expected.

## Results (our dataset, one line at a time, greedy decoding)
| split | CER | WER (space-split) | source |
|---|---|---|---|
| val  | 86.14% | 206.35% | `python -m khmer_ocr.evaluate --model netra --split val` → `results/scores_val.csv` |
| test | 88.28% | n/a (khmercut words: 144%) | recorded in `models/crnn_ctc/training_results/results.json` by the teammate's notebook |

My re-run of the validation set gives the same CER as the recorded 86.14%. WER above 100% is possible: it counts insertions too.

## Setup
```bash
pip install -r models/netra_baseline/requirements.txt
python - <<'PY'
from huggingface_hub import hf_hub_download
for f in ("model.safetensors", "vocab.json"):
    hf_hub_download("Darayut/khmer-text-recognition", f, local_dir="models/netra_baseline/weights")
PY
```
Weights (70 MB, not committed): `models/netra_baseline/weights/{model.safetensors, vocab.json}`. Override with `NETRA_DIR`.
**HF weights:** https://huggingface.co/Darayut/khmer-text-recognition

## Notes
- `recognizer.py` contains the architecture (copied from the notebook `notebooks/crnn_ctc_train_kaggle.ipynb`, section 5) and the preprocessing: line resized to 48 px high, cut into 48 × 100 chunks with 16 px overlap, greedy decoding. The architecture matches the author's `modeling_khmerocr.py` in the Hugging Face repository, and the weights load with `strict=True`.
- The earlier checkpoint `Darayut/netra-ocr-v2` is a different, mid-training snapshot marked "not for use"; it is not what this folder uses.
