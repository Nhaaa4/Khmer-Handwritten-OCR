<div align="center">

<img src="assets/readme-banner.png" alt="Khmer Handwritten Text Recognition — Deep Learning and Transfer Learning" width="100%"/>

# Advancing Khmer Handwritten Text Recognition
### Through Deep Learning and Transfer Learning

**Six OCR approaches evaluated on the same handwritten Khmer dataset with consistent metrics.**

<a href="./paper/Advancing_Khmer_Handwritten_Text_Recognition_through_Deep_Learning-and-Transfer-Learning.pdf"><img alt="Research Report" src="https://img.shields.io/badge/Research-Report-blue"></a>
<a href="./slides/DSG1_Team2-Slides.pdf"><img alt="Presentation" src="https://img.shields.io/badge/Presentation-Slides-orange"></a>
<a href="#demo"><img alt="Demo" src="https://img.shields.io/badge/Demo-Streamlit-red"></a>
<a href="#evaluate-a-model"><img alt="Evaluation" src="https://img.shields.io/badge/Evaluation-CER%20%7C%20WER-green"></a>
<a href="https://huggingface.co/nhaZzz"><img alt="Models" src="https://img.shields.io/badge/Models-6-purple"></a>
<a href="https://github.com/netra-ai-lab/Netra-OCR"><img alt="Reference" src="https://img.shields.io/badge/Reference-Netra--OCR-lightgrey"></a>

</div>

---

## Project Overview

This project compares six approaches to line-level handwritten text recognition. Given a cropped text-line image containing **Khmer, Latin, or mixed-script text**, each model produces a transcription.

| | Details |
|---|---|
| **Task** | Line-level Khmer handwritten text recognition |
| **Models** | CRNN-CTC, SVTRv2, Kiri-OCR, TrOCR, docTR CRNN-VGG16, Netra-OCR |
| **Main metric** | Character Error Rate (CER), lower is better |
| **Additional metrics** | Word Error Rate (WER) and CER by script (Khmer / Latin / mixed) |
| **Dataset split** | 1,606 train / 194 validation / 217 test lines |
| **Project** | CADT Computer Vision course project (2026) |

The class dataset is private and is not committed to this repository. Dataset details and cleaning notes are available in [`docs/datasets.md`](docs/datasets.md).

## Evaluation Results

CER is character error rate; WER is word error rate, calculated by splitting on spaces. Evaluation normalizes predictions and labels to Unicode NFC, removes zero-width characters, and collapses spaces using [`src/khmer_ocr/metrics.py`](src/khmer_ocr/metrics.py).

| Model | Approach | Validation CER | Validation WER | Test CER | Model Weights |
|---|---|---:|---:|---:|---|
| **CRNN-CTC** | Trained from scratch; beam search + character LM | **6.85%** | 51.59% | 5.96%† | [Hugging Face](https://huggingface.co/nhaZzz/khmer-crnn-ctc) |
| SVTRv2 | OpenOCR pretrained checkpoint, fine-tuned | 8.79% | 57.54% | 10.65%† | [Hugging Face](https://huggingface.co/nhaZzz/khmer-svtrv2) |
| Kiri-OCR | `mrrtmob/kiri-ocr`, fine-tuned | 10.08% | 57.34% | 13.30% | [Hugging Face](https://huggingface.co/nhaZzz/kiriocr-handwriting) |
| TrOCR | ViT + Transformer decoder, fine-tuned from KhmerClipper TrOCR | 10.48% | 64.48% | 11.37% | [Hugging Face](https://huggingface.co/nhaZzz/khmer-trocr) |
| docTR CRNN-VGG16 | Trained from scratch on class data + 3 public Khmer sets | 10.00% | 63.69% | 11.79% | [Hugging Face](https://huggingface.co/nhaZzz/khmer-doctr) |
| Netra-OCR | Zero-shot baseline; published model trained on printed Khmer | 86.14% | 206.35% | 88.28%† | [Hugging Face](https://huggingface.co/Darayut/khmer-text-recognition) |

<sub>† Test values from the training notebook's own run (`models/crnn_ctc/training_results/results.json`, `models/svtrv2/weights/metrics.json`); these have not yet been re-scored with the shared `khmer_ocr.evaluate` pipeline. The test split was used once for the final report. “–” means not yet scored on test.</sub>

> **Note:** The validation split contains no Latin or mixed-script lines, so per-script Latin and mixed CER are reported only for the test split. Each model directory contains a README/model card with architecture, training data, settings, and limitations.

## Recognition Pipeline

```mermaid
flowchart LR
    A[Line image<br/>Khmer / Latin / Mixed] --> B[Image preprocessing]
    B --> C[OCR model<br/>CRNN / SVTRv2 / Kiri / TrOCR / docTR / Netra]
    C --> D[Text decoding]
    D --> E[Unicode normalization<br/>NFC + whitespace cleanup]
    E --> F[Transcribed text]
    F --> G[Evaluation<br/>CER / WER / Script CER]
```

## Repository Structure

```text
src/khmer_ocr/       Shared data, metrics, recognizer interface, registry,
                     evaluation CLI, and Hugging Face weight downloader
models/<name>/       Model README, recognizer, weights, and training results
notebooks/           Kaggle training notebooks and EDA
app/                 Streamlit demo and sample images
results/             Validation/test scores and model prediction CSVs
data/                Private class dataset (not committed)
docs/                Dataset details, cleaning notes, and project documentation
paper/               Final research report
slides/              Project presentation
```

## Setup

### Requirements

- Python **3.13 or newer** (tested on 3.14)
- Git and internet connection for first-time model downloads
- Approximately 3 GB free disk space (TrOCR weights alone are about 1.2 GB)
- GPU is optional; models run on laptop CPU, and GPU or Apple MPS is used automatically when available

### 1. Clone the repository

```bash
git clone https://github.com/Nhaaa4/Khmer-Handwritten-OCR.git
cd Khmer-Handwritten-OCR
```

### 2. Install dependencies

**Using uv (recommended):**

```bash
uv sync
uv pip install --no-deps kiri-ocr==0.2.15
```

**Or using pip:**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
pip install --no-deps kiri-ocr==0.2.15
```

The `kiri-ocr` package is required only for the Kiri model.

### 3. SVTRv2: get OpenOCR

OpenOCR is a third-party dependency and is not stored in this repository.

```bash
git clone https://github.com/Topdu/OpenOCR models/svtrv2/OpenOCR
git -C models/svtrv2/OpenOCR checkout 7573a6a7527deae9012a7e0721ecc6f0fb5c3a61
```

### 4. Model weights

No manual download is normally required. On first demo launch or evaluation, missing weights are downloaded from Hugging Face into `models/<name>/weights/`. Existing files are not overwritten.

To disable automatic downloads:

```bash
export KHMER_OCR_NO_DOWNLOAD=1
```

To use weights stored elsewhere, set the model-specific directory variable: `KIRI_DIR`, `CRNN_DIR`, `SVTRV2_DIR`, `TROCR_DIR`, `DOCTR_DIR`, or `NETRA_DIR`.

### 5. Dataset

The private class dataset is required for evaluation, but not for the demo. Place it under `data/` with `train/`, `val/`, and `test/` directories, each containing a `metadata.csv` and its line images. Alternatively, set:

```bash
export KHMER_OCR_DATA=/path/to/dataset
```

See [`docs/datasets.md`](docs/datasets.md) for the expected structure and metadata columns.

## Evaluate a Model

Set the shared source path before running evaluation:

```bash
# macOS / Linux
export PYTHONPATH=src

# Windows PowerShell
$env:PYTHONPATH="src"
```

Evaluate a model on the validation split:

```bash
python -m khmer_ocr.evaluate --model crnn --split val
```

Available model names: `crnn`, `svtrv2`, `kiri`, `trocr`, `doctr`, `netra`.

For final test evaluation, explicitly confirm test usage:

```bash
python -m khmer_ocr.evaluate --model crnn --split test --confirm-test
```

Evaluation reports CER, WER, and CER per script, and writes:

- `results/scores_<split>.csv` — one row per model; replaced when that model is re-run
- `results/predictions/<model>_<split>.csv` — `line_id, prediction` columns

Use `--limit 20` for a quick smoke test; it writes no result files. Models with missing weights or packages report the missing requirements rather than returning fabricated scores.


## Train a Model

Training is performed in Kaggle notebooks using a GPU (free T4 was used). Each notebook installs dependencies, loads the class dataset and any additional data, trains, selects the best epoch using **validation only**, then exports weights and a `training_results` folder. The test split is not used for training or model selection.

| Model | Training Notebook | Initialization | Training Data | Output |
|---|---|---|---|---|
| CRNN-CTC | [`crnn_ctc_train_kaggle.ipynb`](notebooks/crnn_ctc_train_kaggle.ipynb) | Scratch | Class train + 3 public handwriting sets | `best.pt`, `results.json`, curves |
| SVTRv2 | [`svtrv2_train_kaggle.ipynb`](notebooks/svtrv2_train_kaggle.ipynb) + [`svtrv2_eval.ipynb`](notebooks/svtrv2_eval.ipynb) | OpenOCR checkpoint | Class train + 3 public sets | `model_state_dict.pt`, `train_config.json` |
| Kiri-OCR | [`kiri_03_finetune_kaggle.ipynb`](notebooks/kiri_03_finetune_kaggle.ipynb) (EDA `kiri_01`, zero-shot `kiri_02`, evaluation `kiri_04`) | `mrrtmob/kiri-ocr` | Class train + 3 public sets | `model.safetensors`, `config.json` |
| TrOCR | [`trocr_finetune_kaggle.ipynb`](notebooks/trocr_finetune_kaggle.ipynb) | KhmerClipper TrOCR checkpoint | Class train only | Hugging Face-format model folder |
| docTR CRNN-VGG16 | [`doctr_khmer_from_scratch_kaggle.ipynb`](notebooks/doctr_khmer_from_scratch_kaggle.ipynb) | Scratch | Class train + 3 public sets (12.6k lines) | `doctr_scratch_best.pth`, metrics, predictions |
| Netra-OCR | — | Published checkpoint | Zero-shot | — |

Older docTR attempts (`doctr_khmer_train_kaggle.ipynb`, `doctr_khmer_train_v2_kaggle.ipynb`) are retained for reference. The 32 px scratch notebook is an earlier run; the model artifacts in `models/doctr` correspond to the later 64 px run, whose notebook is not yet in the repository.

### Reproduce a model

1. Open the listed notebook in Kaggle, enable a GPU, and attach the class dataset plus any public datasets required by that model.
2. Run the notebook. Hyperparameters, epochs, seed 42, and augmentation settings are recorded in the notebook and its `training_results/`.
3. Download the exported weights and place them in `models/<name>/weights/` (or set the model directory environment variable).
4. Run the shared evaluation command to reproduce the README results.
5. Upload weights to Hugging Face and add the model entry to `HUB` in `src/khmer_ocr/hub.py`.

Training-data cleaning, de-duplication against validation/test images, and dropped/unannotated lines are documented per model. For docTR, no samples were dropped; `models/doctr/training_results/needs_annotation.csv` lists 274 Laysopanha images without labels.

## Demo

Run the Streamlit interface from the repository root:

```bash
streamlit run app/streamlit_app.py
```

Then open [http://localhost:8501](http://localhost:8501).

Upload a cropped handwritten text-line image (or choose a sample) and select **Extract text**. Each available model returns its transcription and processing time; unavailable models show the reason. The first run downloads missing weights, so initial startup may take a while.

<div align="center">

<img src="assets/demo.png.png" alt="Khmer Handwritten Text Recognition — Deep Learning and Transfer Learning" width="100%"/>

</div>

## Troubleshooting

| Issue | Suggested fix |
|---|---|
| A model appears as unavailable in the demo | Install its required package and check that model weights can download |
| SVTRv2 reports missing `OpenOCR/openrec` | Follow the OpenOCR setup step above |
| Kiri reports a missing package | Install `kiri-ocr==0.2.15` using the command above |
| `ModuleNotFoundError: khmer_ocr` | Set `PYTHONPATH=src` from the repository root |
| Offline or blocked downloads | Download model folders from the Hugging Face links in the results table into `models/<name>/weights/`, then set `KHMER_OCR_NO_DOWNLOAD=1` |
| Evaluation cannot find the dataset | Follow the dataset setup step; the demo does not require the dataset |
| docTR reports 15.96% validation / 19.96% test CER | This is the earlier 32 px run; the README reports the later 64 px run using `doctr_scratch_best.pth` (63 MB) |

## Acknowledgements

Thanks to the authors and contributors of Kiri-OCR, Netra-OCR, OpenOCR (SVTRv2), TrOCR, docTR, and KhmerClipper; the public Thareah, SoyVitou, and LaySopanha handwriting datasets; and the CADT Computer Vision course and students who created and labelled the class dataset.
## References

### Research Papers and Model Documentation
### Research Papers

- [Graves et al. (2006) — Connectionist Temporal Classification (CTC)](paper/references/papers/%5B1%5D%20graves2006ctc.pdf)
- [Shi et al. (2017) — CRNN for Scene Text Recognition](paper/references/papers/%5B2%5D%20shi2017crnn.pdf)
- [Li et al. (2021) — TrOCR](paper/references/papers/%5B4%5D%20li2021trocr.pdf)
- [Du et al. (2024) — SVTRv2](paper/references/papers/%5B5%5D%20du2024svtrv2.pdf)
- [Vaswani et al. (2017) — Attention Is All You Need](paper/references/papers/%5B9%5D%20vaswani2017attention.pdf)
- [Dosovitskiy et al. (2021) — An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale](paper/references/papers/%5B10%5D%20dosovitskiy2021vit.pdf)
- [Baek et al. (2019) — What Is Wrong With Scene Text Recognition Model Comparisons?](paper/references/papers/%5B11%5D%20baek2019wrong.pdf)
- [Hannun (2014) — Deep Speech: Scaling Up End-to-End Speech Recognition](paper/references/papers/%5B12%5D%20hannun2014deepspeech.pdf)
- [Yosinski et al. (2014) — How Transferable Are Features in Deep Neural Networks?](paper/references/papers/%5B13%5D%20yosinski2014transfer.pdf)

- [docTR](paper/references/resources/%5B3%5D%20doctr.md) — Document Text Recognition framework and OCR architecture.
- [OpenOCR](paper/references/resources/%5B6%5D%20openocr.md) — Open-source OCR framework and SVTRv2 implementation.
- [Kiri-OCR](paper/references/resources/%5B7%5D%20kiriocr.md) — Khmer OCR model and fine-tuning reference.
- [Netra-OCR](paper/references/resources/%5B8%5D%20netraocr.md) — Khmer text recognition baseline and pretrained model.
- [Thareah Dataset](paper/references/resources/%5B14%5D%20thareah.md) — Khmer handwritten text dataset reference.
- [SoyVitou Dataset](paper/references/resources/%5B15%5D%20soyvitou.md) — Khmer handwriting and synthetic text dataset reference.
- [LaySopanha Dataset](paper/references/resources/%5B16%5D%20laysopanha.md) — Khmer handwritten text dataset reference.
- [KhmerClipper](paper/references/resources/%5B17%5D%20khmerclipper.md) — Khmer OCR and TrOCR pretrained model reference.
- [docTR Model Documentation](paper/references/resources/doctr_README.md) — Training configuration, model details, and implementation notes.
- [Khmercut](paper/references/resources/%5B18%5D%20khmercut.md) — Khmer word segmentation toolkit.

### External Resources

- [Netra-OCR GitHub Repository](https://github.com/netra-ai-lab/Netra-OCR) — OCR project reference and README design inspiration.
- [Netra-OCR Pretrained Model](https://huggingface.co/Darayut/khmer-text-recognition) — Published Khmer text recognition model used as a zero-shot baseline.
- [TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models](https://arxiv.org/abs/2109.10282) — Transformer-based OCR architecture and pretrained model approach.
- [An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) — Vision Transformer architecture reference.

