# Advancing Khmer Handwritten Text Recognition through Deep Learning and Transfer Learning

Six ways of reading Khmer handwriting, compared on the same data with the same metrics. The input is one cropped text line (Khmer, Latin or mixed); the output is its transcription. Course project, CADT Computer Vision (2026). See the [full report](paper/Advancing_Khmer_Handwritten_Text_Recognition_through_Deep_Learning-and-Transfer-Learning.pdf) and [presentation slides](slides/DSG1_Team2-Slides.pdf).

| | |
|---|---|
| Task | line-level Khmer handwritten text recognition |
| Main metric | CER (character error rate, lower is better), also WER and CER per script (Khmer / Latin / mixed) |
| Scoring | Unicode NFC on both prediction and label, zero-width characters removed, spaces collapsed (`src/khmer_ocr/metrics.py`) |
| Data | class dataset, fixed split: 1,606 train / 194 val / 217 test lines (not committed, see [`docs/datasets.md`](docs/datasets.md)) |

## Results

CER = character error rate, WER = word error rate (split on spaces). Validation numbers come from `python -m khmer_ocr.evaluate` and mirror `results/scores_val.csv`. The test split was used once, for the final report (`results/scores_test.csv`); "–" means that model has not been scored on test yet. † from the training notebook's own run (`models/crnn_ctc/training_results/results.json`, `models/svtrv2/weights/metrics.json`), not yet re-scored with `khmer_ocr.evaluate`.

| model | how it was built | folder | val CER | val WER | test CER | weights |
|---|---|---|---|---|---|---|
| CRNN-CTC | **trained from scratch** (beam search + character LM) | [`models/crnn_ctc`](models/crnn_ctc) | 6.85% | 51.59% | 5.96%† | [HF](https://huggingface.co/nhaZzz/khmer-crnn-ctc) |
| SVTRv2 | pretrained OpenOCR checkpoint, **fine-tuned** | [`models/svtrv2`](models/svtrv2) | 8.79% | 57.54% | 10.65%† | [HF](https://huggingface.co/nhaZzz/khmer-svtrv2) |
| Kiri-OCR | pretrained `mrrtmob/kiri-ocr`, **fine-tuned** | [`models/kiri`](models/kiri) | 10.08% | 57.34% | 13.30% | [HF](https://huggingface.co/nhaZzz/kiriocr-handwriting) |
| TrOCR | ViT + Transformer decoder, **fine-tuned** from `kcsheang/khmerclipper-trocr-khmer` | [`models/trocr`](models/trocr) | 10.48% | 64.48% | 11.37% | [HF](https://huggingface.co/nhaZzz/khmer-trocr) |
| docTR CRNN-VGG16 | **trained from scratch** on class train + 3 public Khmer sets | [`models/doctr`](models/doctr) | 10.00% | 63.69% | 11.79% | [HF](https://huggingface.co/nhaZzz/khmer-doctr) |
| Netra-OCR | **zero-shot baseline**, used as published (trained on printed Khmer) | [`models/netra_baseline`](models/netra_baseline) | 86.14% | 206.35% | 88.28%† | [HF](https://huggingface.co/Darayut/khmer-text-recognition) (third party) |

The validation split has no Latin or mixed lines, so the per-script Latin and mixed CER only fill in on the test split. Each model folder has its own README (the same text as its Hugging Face model card) with the architecture, training data, settings and limits.

## Repository layout

```
src/khmer_ocr/   shared code: data.py, metrics.py, base.py (Recognizer interface), registry.py,
                 evaluate.py (scoring CLI), hub.py (weight download from Hugging Face)
models/<name>/   one folder per model: README, recognizer.py, training_results/
notebooks/       Kaggle training notebooks and EDA (one per model, listed below)
app/             Streamlit demo (+ samples/, static/)
results/         scores_val.csv, scores_test.csv, predictions/<model>_<split>.csv
data/            the private class dataset (not committed)
docs/            datasets.md (all datasets, counts, cleaning), project description
[paper/](paper/Advancing_Khmer_Handwritten_Text_Recognition_through_Deep_Learning-and-Transfer-Learning.pdf) [slides/](slides/DSG1_Team2-Slides.pdf)   report and presentation
```

## Setup

You need **Python 3.13 or newer** (tested on 3.14), `git`, an internet connection for the first run, and about 3 GB of free disk space (the TrOCR weights alone are 1.2 GB). No GPU is needed: every model runs on a laptop CPU (a GPU or Apple MPS is used automatically when it exists).

**1. Get the code**

```bash
git clone https://github.com/Nhaaa4/Khmer-Handwritten-OCR.git
cd Khmer-Handwritten-OCR
```

**2. Install the packages** (choose one)

```bash
# with uv (recommended: it reads pyproject.toml / uv.lock, so everyone gets the same versions)
uv sync
uv pip install --no-deps kiri-ocr==0.2.15      # only for the Kiri model; --no-deps keeps your torch

# or with pip
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps kiri-ocr==0.2.15
```

**3. SVTRv2 only: clone the OpenOCR code** (third-party, not stored in this repository)

```bash
git clone https://github.com/Topdu/OpenOCR models/svtrv2/OpenOCR
git -C models/svtrv2/OpenOCR checkout 7573a6a7527deae9012a7e0721ecc6f0fb5c3a61
```

**4. Weights: nothing to do.** They are not stored in git. The first time you start the demo or run `evaluate`, any missing weights are downloaded from Hugging Face into `models/<name>/weights/` (existing files are never overwritten; the download is about 1.6 GB in total). Set `KHMER_OCR_NO_DOWNLOAD=1` to switch that off, or `<NAME>_DIR=/path` (`KIRI_DIR`, `CRNN_DIR`, `SVTRV2_DIR`, `TROCR_DIR`, `DOCTR_DIR`, `NETRA_DIR`) to use weights from another folder.

**5. Dataset (only needed for `evaluate`, not for the demo).** The class dataset is private and not committed. Put it in `data/` (`train/ val/ test/`, each with a `metadata.csv` and the line images), or point `KHMER_OCR_DATA=/path/to/folder` at the folder that contains them. The layout and columns are in [`docs/datasets.md`](docs/datasets.md).

Commands below are written for an activated environment. With uv, put `uv run` in front (for example `uv run streamlit run app/streamlit_app.py`). The scoring commands need the shared code on the path: `export PYTHONPATH=src` (Windows PowerShell: `$env:PYTHONPATH="src"`). The demo sets the path itself.

**Something not working?**

| symptom | fix |
|---|---|
| a model is listed as "unavailable" in the demo | the message names the missing file or package; install it as above, or check your connection so the weights can download |
| SVTRv2 says `OpenOCR/openrec` is missing | do step 3 |
| Kiri says a package is missing | run the `kiri-ocr` line of step 2 |
| `ModuleNotFoundError: khmer_ocr` | `export PYTHONPATH=src` (run from the repository root) |
| download is blocked or you are offline | download each model folder from the Hugging Face links in the table above, put the files in `models/<name>/weights/`, and set `KHMER_OCR_NO_DOWNLOAD=1` |
| `evaluate` says the data folder is missing | step 5; the demo does not need the dataset |
| docTR scores 15.96% val / 19.96% test | you have the first docTR run (32 px). The table above is for the 64 px run (`doctr_scratch_best.pth`, 63 MB, [`models/doctr`](models/doctr)); use that file in `models/doctr/weights/` |

## Evaluate a model

```bash
python -m khmer_ocr.evaluate --model crnn --split val        # crnn | svtrv2 | kiri | trocr | doctr | netra
python -m khmer_ocr.evaluate --model crnn --split test --confirm-test   # final report only
```

This prints CER, WER and CER per script, then writes:
- `results/scores_<split>.csv`: one row per model (replaced when you re-run that model),
- `results/predictions/<model>_<split>.csv`: `line_id, prediction` (the format the course asks for).

`--limit 20` is a quick smoke test that writes nothing. The test split needs `--confirm-test` so it is not used by accident. A model whose weights or packages are missing exits with a list of what is missing, never with made-up numbers.

## Train a model

Training runs on Kaggle (free T4 GPU) from the notebooks below, not locally. Every notebook has the same shape: install packages, load the class dataset (plus extra data where noted), train, pick the best epoch **on the validation split**, export the weights and a `training_results` folder. The test split is never used for training or model selection.

| model | notebook | start from | training data | what it produces |
|---|---|---|---|---|
| CRNN-CTC | [`crnn_ctc_train_kaggle.ipynb`](notebooks/crnn_ctc_train_kaggle.ipynb) | scratch | class train + 3 public handwriting sets | `best.pt`, `results.json`, curves |
| SVTRv2 | [`svtrv2_train_kaggle.ipynb`](notebooks/svtrv2_train_kaggle.ipynb) (+ [`svtrv2_eval.ipynb`](notebooks/svtrv2_eval.ipynb)) | OpenOCR checkpoint | class train + 3 public sets | `model_state_dict.pt`, `train_config.json` |
| Kiri-OCR | [`kiri_03_finetune_kaggle.ipynb`](notebooks/kiri_03_finetune_kaggle.ipynb) (EDA `kiri_01`, zero-shot `kiri_02`, evaluation `kiri_04`) | `mrrtmob/kiri-ocr` | class train + 3 public sets | `model.safetensors`, `config.json` |
| TrOCR | [`trocr_finetune_kaggle.ipynb`](notebooks/trocr_finetune_kaggle.ipynb) | `kcsheang/khmerclipper-trocr-khmer` | class train only | HF-format model folder |
| docTR CRNN-VGG16 | [`doctr_khmer_from_scratch_kaggle.ipynb`](notebooks/doctr_khmer_from_scratch_kaggle.ipynb) | scratch | class train + 3 public sets (12.6k lines) | `doctr_scratch_best.pth`, metrics, predictions |
| Netra-OCR | none | published checkpoint | none (zero-shot) | – |

`doctr_khmer_train_kaggle.ipynb` and `doctr_khmer_train_v2_kaggle.ipynb` are earlier docTR attempts, kept for the record. `doctr_khmer_from_scratch_kaggle.ipynb` is the first from-scratch run (32 px input). The weights and `training_results/` in `models/doctr` come from the later 64 px run, whose notebook is not in the repository yet.

To reproduce a model:
1. Create a Kaggle notebook from the file above, turn on a GPU, and add the class dataset (and the public sets named in the model's README) as inputs.
2. Run all cells. Settings (learning rate, epochs, seed 42, augmentation) are at the top of each notebook and recorded in the model's `training_results/` folder.
3. Download the exported weights, put them in `models/<name>/weights/` (or set `<NAME>_DIR`), then run `evaluate` as above to get the numbers in this README with the shared scoring code.
4. Upload the weights to Hugging Face and add them to `HUB` in `src/khmer_ocr/hub.py`.

Training data cleaning (de-duplication against the val/test images, dropped or unannotated lines) is described per model; for docTR no sample was dropped, and `models/doctr/training_results/needs_annotation.csv` lists the 274 Laysopanha images without a label.

## Demo

```bash
streamlit run app/streamlit_app.py        # then open http://localhost:8501
```

Upload an image of one handwritten line (or click a sample) and press **Extract text**. Every model that can run reads it and shows its text and time; the others are listed with the reason they cannot run. The first start downloads any missing weights from Hugging Face (several hundred MB in total), so it takes a while.

`models/svtrv2/OpenOCR/` is a third-party clone (ignored by git; see `models/svtrv2/README.md` for the pinned commit).

## Acknowledgements

Thanks to the authors of Kiri-OCR, Netra-OCR, OpenOCR (SVTRv2), TrOCR, docTR and KhmerClipper, to the authors of the public Thareah, SoyVitou and LaySopanha handwriting datasets, and to the CADT Computer Vision course and the students who wrote and labelled the class dataset.
