"""Dataset access: load splits, clean labels, and load extra datasets.

Expected layout (see docs/datasets.md):  <root>/<split>/metadata.csv  +  <root>/<split>/<images>
`root` defaults to ./data and can be changed with the KHMER_OCR_DATA environment variable.
"""
import csv
import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get('KHMER_OCR_DATA', REPO_ROOT / 'data')).expanduser()
SPLITS = ('train', 'val', 'test')
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def clean_text(text: str) -> str:
    """The label normalisation used everywhere: Unicode NFC, zero-width spaces (U+200B) removed, trimmed."""
    return unicodedata.normalize('NFC', text or '').replace('\u200b', '').strip()


def detect_script(text: str) -> str:
    """'khmer' | 'latin' | 'mixed' | 'other', from the letters in the text (digits and ASCII punctuation are neutral)."""
    has_kh = any('\u1780' <= c <= '\u17ff' or '\u19e0' <= c <= '\u19ff' for c in text)
    # Latin = ASCII letters. Digits, punctuation, spaces and other symbols are neutral.
    # Fallback for datasets without a `script` column; it matches 2016 of the 2017 lines of the class dataset's
    # own labels (the exception is one line that contains the symbol '÷', which the dataset calls 'mixed').
    has_lat = any(c.isascii() and c.isalpha() for c in text)
    if has_kh and has_lat:
        return 'mixed'
    if has_kh:
        return 'khmer'
    if has_lat:
        return 'latin'
    return 'other'


@dataclass(frozen=True)
class Sample:
    line_id: str                      # unique id of the line (file name for folder datasets)
    text: str                         # cleaned ground truth
    script: str                       # khmer / latin / mixed / other
    image_path: Optional[Path] = None
    image: Optional[Image.Image] = None   # set instead of image_path by in-memory datasets (e.g. Hugging Face)

    def open(self) -> Image.Image:
        """The line image as RGB."""
        img = self.image if self.image is not None else Image.open(self.image_path)
        return img.convert('RGB')


def load_folder(folder: Path) -> List[Sample]:
    """Load one split folder that contains metadata.csv (columns: file_name, text, optional script) and images."""
    folder = Path(folder)
    meta = folder / 'metadata.csv'
    if not meta.is_file():
        raise FileNotFoundError(
            f'{meta} not found. Expected <split>/metadata.csv + images. See docs/datasets.md '
            f'(the data folder is not committed; set KHMER_OCR_DATA to its location).')
    samples = []
    with open(meta, encoding='utf-8', newline='') as fh:
        for row in csv.DictReader(fh):
            text = clean_text(row['text'])
            path = folder / row['file_name']
            if not path.is_file():
                raise FileNotFoundError(f'Image listed in {meta} is missing: {path}')
            script = (row.get('script') or '').strip().lower() or detect_script(text)
            samples.append(Sample(row['file_name'], text, script, image_path=path))
    return samples


def load_split(split: str, root: Optional[Path] = None) -> List[Sample]:
    if split not in SPLITS:
        raise ValueError(f'split must be one of {SPLITS}, got {split!r}')
    return load_folder(Path(root or DATA_DIR) / split)


# ---------------------------------------------------------------- extra datasets
def load_extra_folder(root: Path, split: str = 'train') -> List[Sample]:
    """An extra dataset stored in the same layout as ours (<root>/<split>/metadata.csv + images)."""
    return load_split(split, root)


def samples_from_records(records: Iterable[dict], image_col: str = 'image', text_col: str = 'text',
                         id_prefix: str = 'extra') -> Iterator[Sample]:
    """Turn dict-like records with a PIL image and a text field into Samples.
    Works on any iterable, including a Hugging Face `datasets.Dataset`."""
    for i, rec in enumerate(records):
        text = clean_text(rec[text_col])
        yield Sample(f'{id_prefix}_{i:07d}', text, detect_script(text), image=rec[image_col])


def load_hf_dataset(repo_id: str, split: str = 'train', image_col: str = 'image', text_col: str = 'text',
                    limit: Optional[int] = None, **kwargs) -> List[Sample]:
    """Load a Hugging Face image+text dataset (needs `pip install datasets`). All images are held in memory,
    so use `limit` for large datasets."""
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError('Loading Hugging Face datasets needs the `datasets` package: pip install datasets') from e
    ds = load_dataset(repo_id, split=split, **kwargs)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return list(samples_from_records(ds, image_col, text_col, id_prefix=repo_id.replace('/', '_')))
