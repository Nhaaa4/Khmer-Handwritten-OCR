# Datasets

Every model is scored on the same **class dataset** (validation and test). Some models also trained on public Khmer handwriting sets, always for training only. This page lists what exists, how it was made and cleaned, and exactly which lines each model saw.

## 1. Class dataset (main data)

Line-level handwriting from CADT Computer Vision students' own notebooks. The data is private and not committed; this page is its only dataset description.

**Folder layout.** Put the data in `data/` at the repo root, or set `KHMER_OCR_DATA=/path/to/folder` to the folder that contains the three splits:
```
data/
├── train/   metadata.csv   P-XXXXXX_01.png  P-XXXXXX_02.png ...
├── val/     metadata.csv   ...
└── test/    metadata.csv   ...      (final report only)
```

**Files and columns.** Each split folder (`train/`, `val/`, `test/`) holds the line images and a `metadata.csv` with `file_name, text, script, legibility, page_id, writer_id`. Only `file_name` and `text` are required; `script` is derived from the text if missing. `stats.json` holds the counts.

**Loading.**
```python
from khmer_ocr.data import load_split
samples = load_split("val")                 # reads data/val/metadata.csv (or $KHMER_OCR_DATA)
# or, outside this repo:
from datasets import load_dataset
ds = load_dataset("imagefolder", data_dir="khmer_hw_ocr")   # ds["train"][0] -> {'image': ..., 'text': ..., 'script': ...}
```

**How it was made**
1. *Collection:* each student photographed 15 pages of their own handwriting.
2. *Annotation:* each page was transcribed independently by two students in Label Studio, following the course annotation guideline. The instructors reviewed the lines where the two transcriptions disagreed.
3. *Release:* text lines were cropped from the pages, each with its final transcription and a script tag, and released with a fixed train / val / test split. The release's own notes describe it as the "gold" lines, where both annotators' transcriptions were identical; the course description also says the instructors reviewed the disagreements. We did not re-check how each line was resolved, so confirm this with the instructors before stating it in the paper.
4. *Text normalisation:* Unicode NFC, zero-width characters removed (`khmer_ocr.data.clean_text`).

| split | lines | pages | writers | use |
|---|---|---|---|---|
| train | 1,606 | 363 | 36 | training |
| val | 194 | 53 | 6 | model selection and tuning |
| test | 217 | 51 | 6 | final report only, never trained or tuned on |

- **Split by writer:** no writer appears in more than one split, so scores measure generalisation to unseen handwriting.
- **Scripts:** each line is tagged `khmer`, `latin`, `mixed` or `other`, derived from its characters. Val has only Khmer lines. Test has 215 Khmer and 2 mixed lines and no Latin-only lines, so per-script CER for Latin is empty and the mixed figure rests on 2 lines.
- **Size:** it is small (about 1.6k training lines), which is why most models start from a pretrained checkpoint or add public data.
- **Label noise:** the course notes that class labels still contain some errors. Cleaning the training data is allowed; what each model did is in section 4.
- **Rules:** course use only. Do not redistribute, do not try to identify writers, and report test scores once after choosing the model on val.

## 2. Public datasets used for extra training data

None of these is ever used in val or test.

| dataset | source | licence | granularity | rows |
|---|---|---|---|---:|
| Thareah Khmer handwriting | [`Thareah/khmer-handwriting`](https://huggingface.co/datasets/Thareah/khmer-handwriting) (Hugging Face) | MIT | text lines | 2,891 |
| SoyVitou Khmer handwritten 4.2k | [`SoyVitou/khmer-handwritten-dataset-4.2k`](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k) (Hugging Face) | MIT | text lines | 4,202 |
| LaySopanha Khmer handwritten | [`LaySopanha/Khmer-Handwritten-Dataset`](https://github.com/LaySopanha/Khmer-Handwritten-Dataset) (GitHub) | CC BY 4.0 | short text (words and short lines) | 3,915 |

Row counts are the labelled rows before cleaning.

**Printed or synthetic data in pretrained models.** The pretrained starting points were themselves trained by their authors on other data, not by us:
- Kiri-OCR (`mrrtmob/kiri-ocr`): `mrrtmob/km_en_image_line` and `mrrtmob/khmer_english_ocr_image_line`.
- TrOCR (`kcsheang/khmerclipper-trocr-khmer`): many printed and synthetic Khmer sets plus Thareah and SoyVitou 4.2k. Its card does not list our class data. See the [base model card](https://huggingface.co/kcsheang/khmerclipper-trocr-khmer).
- Netra-OCR (`Darayut/khmer-text-recognition`): printed Khmer. It is used as published, with no training on our data.
- SVTRv2 starts from the OpenOCR pretrained checkpoint.

## 3. What each model trained on

| model | class train | Thareah | SoyVitou | LaySopanha | lines used for training | validation |
|---|---:|---:|---:|---:|---|---|
| CRNN-CTC | 1,606 | yes | yes | yes | 12,605 (notebook output; also used to build the character LM) | class val |
| SVTRv2 | 1,606 | 2,891 | 4,202 | 3,915 | up to 12,614 before the notebook's text cleaning (exact final count not recorded) | class val |
| Kiri-OCR | 1,606 (repeated 2x per epoch) | 2,813 | 3,365 | 3,882 | after de-duplication and leak check | class val |
| docTR (from scratch) | 1,606 | 2,891 | 4,202 | 3,915 | 12,614 | class val |
| TrOCR | 1,606 | no | no | no | 1,606 | class val |
| Netra-OCR | none (zero-shot) | – | – | – | 0 | – |

## 4. Cleaning and leak control

- **Kiri-OCR:** each public set is cleaned in steps (non-empty text, contains Khmer, all characters in the model vocabulary, then a leak check against class val and test). Counts per step are in `models/kiri/training_results/data_counts.csv`: Thareah 2,891 to 2,813, SoyVitou 4,202 to 3,365, LaySopanha 3,915 to 3,882.
- **CRNN-CTC and SVTRv2:** the training notebooks removed copies and near-duplicates of class val and test images; the SVTRv2 notebook found none.
- **docTR:** every source was checked (all rows resolve to an image and have non-empty text), near-duplicates were detected with a 12-bit image hash, and samples were dropped or flagged:
  - `models/doctr/training_results/dropped_samples.csv`: 1,606 extra "gold" copies of the class train lines, dropped as exact duplicates inside train.
  - `models/doctr/training_results/needs_annotation.csv`: 274 images flagged as needing re-annotation.
  - `models/doctr/training_results/dataset_summary.csv`: per-source image counts and granularity.
- **Normalisation everywhere:** NFC, zero-width characters removed, spaces collapsed. The same rule is applied to predictions and labels when scoring (`src/khmer_ocr/metrics.py`).

## 5. Rules for adding data

- Extra data goes to training only. Val and test stay the class data so scores are comparable across groups.
- Check an extra set for copies of val and test images before using it.
- Load extra data with `khmer_ocr.data.load_extra_folder` (folder with `metadata.csv`) or `load_hf_dataset` (Hugging Face).
- In the paper, state exactly which datasets you trained on and how many lines came from each (section 3 is the starting point).
