# Datasets

| dataset | use | lines | where |
|---|---|---|---|
| Class handwriting set `khmer_hw_ocr_v2.0_gold` | train / val / test (split by writer) | 1,606 / 194 / 217 | `data/` (private, not committed) |
| _extra datasets the team uses for training_ | _add one row each: name, source link, licence, lines, how it is loaded_ | | `khmer_ocr.data.load_extra_folder` / `load_hf_dataset` |

Never use extra data in `val` or `test`: they must stay the class data so scores are comparable. The class dataset card is `docs/dataset_card.md`.
