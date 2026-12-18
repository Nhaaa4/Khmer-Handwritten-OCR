# TrOCR

Registry key `trocr`. Owner: member 2. **Status: not implemented yet** (the demo and `evaluate` report this honestly).

## Fill in
- **Approach**: what the model is and why.
- **Hyperparameters**: learning rate, batch size, epochs, image height, augmentation, seed.
- **Train**: `train.py` or a notebook in `notebooks/` (name it `<member>_<model>_*.ipynb`).
- **Weights**: do not commit them; upload to Hugging Face and put the link here. Put local copies in `models/trocr/weights/`.
- **Results**: run `python -m khmer_ocr.evaluate --model trocr --split val`; it updates `results/scores_val.csv` and `results/predictions/trocr_val.csv`.

## Implement
Edit `recognizer.py`: build the model in `load()`, return the text of one line image in `predict(image)`, delete `status()`.
Optionally override `predict_detailed()` to also return a confidence (only if it is meaningful).
Add this model's extra packages to `requirements.txt`. Import heavy libraries inside `load()` so other members are not affected.
