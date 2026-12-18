# data/

**Not committed.** This is the private class dataset (CADT Computer Vision students' handwriting). Only this README is tracked.

Expected layout: one folder per split, each with a `metadata.csv` and the line images:

```
data/
├── train/   metadata.csv   P-XXXXXX_01.png  P-XXXXXX_02.png ...
├── val/     metadata.csv   ...
└── test/    metadata.csv   ...      (used once, for the final report)
```

`metadata.csv` columns: `file_name, text, script, legibility, page_id, writer_id`
(`script` is `khmer` / `latin` / `mixed` / `other`; only `file_name` and `text` are required, `script` is derived if missing).
Text is Unicode NFC with zero-width spaces removed (`khmer_ocr.data.clean_text` re-applies this on load).

Current copy of the data: train 1,606 lines, val 194, test 217. Splits are by writer. Full dataset card: `docs/dataset_card.md`.

Keep the data somewhere else? Set `KHMER_OCR_DATA=/path/to/folder` (the folder that contains `train/ val/ test/`).
Extra datasets in the same layout load with `khmer_ocr.data.load_extra_folder`; Hugging Face datasets with `load_hf_dataset`.
