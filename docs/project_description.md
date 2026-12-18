# Project description

**Goal.** Recognise Khmer handwriting at line level: input one cropped line image, output its text. Each team member trains or evaluates one approach on the same data and the same metrics, so results are comparable.

**Task definition.** One line per image, not full pages. Labels are Unicode NFC with zero-width spaces removed (`khmer_ocr.data.clean_text`).

**Metrics** (`src/khmer_ocr/metrics.py`, the only implementation). CER = character edits / reference characters (Unicode code points). WER = word edits / reference words, split on spaces. Corpus scores add up edits over all lines before dividing. CER is also reported per script (khmer / latin / mixed).

**Protocol.** Train on `train`, choose models and hyper-parameters on `val`, touch `test` once at the end (`evaluate --split test --confirm-test`). The splits are by writer, so a model never sees the test writers during training.

**Models** (one folder each in `models/`): Netra-OCR zero-shot baseline, Kiri, TrOCR, CRNN-CTC, plus the SVTRv2 fine-tune. See each folder's README for status and results.
