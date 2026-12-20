"""Download missing model weights from the Hugging Face Hub.

Each model keeps its weights in models/<folder>/weights/ (or the folder named by its env var, for example
KIRI_DIR). `fetch_weights()` downloads only the files that are not there yet, so local files always win and
nothing is overwritten. It never raises: when the network or the repo is unavailable it returns a message,
and the model then shows its usual "weights are missing" status.

Set KHMER_OCR_NO_DOWNLOAD=1 to switch downloading off.
"""
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .data import REPO_ROOT

# registry key -> where the weights live and which files are needed (None = every file of the repo)
HUB: Dict[str, dict] = {
    'kiri': dict(repo='nhaZzz/kiriocr-handwriting', folder='kiri', env='KIRI_DIR',
                 files=['model.safetensors', 'model_meta.json', 'vocab.json']),
    'crnn': dict(repo='nhaZzz/khmer-crnn-ctc', folder='crnn_ctc', env='CRNN_DIR',
                 files=['best.pt']),
    'svtrv2': dict(repo='nhaZzz/khmer-svtrv2', folder='svtrv2', env='SVTRV2_DIR',
                   files=['model_state_dict.pt', 'vocab.json', 'preprocess.json', 'architecture.yaml']),
    'trocr': dict(repo='nhaZzz/khmer-trocr', folder='trocr', env='TROCR_DIR', files=None),
    'doctr': dict(repo='nhaZzz/khmer-doctr', folder='doctr', env='DOCTR_DIR',
                  files=['doctr_scratch_best.pth', 'vocab.json', 'preprocess.json']),
    'netra': dict(repo='Darayut/khmer-text-recognition', folder='netra_baseline', env='NETRA_DIR',
                  files=['model.safetensors', 'vocab.json']),
}
SKIP = {'README.md', '.gitattributes'}


def weights_dir(key: str) -> Path:
    spec = HUB[key]
    return Path(os.environ.get(spec['env'], REPO_ROOT / 'models' / spec['folder'] / 'weights')).expanduser()


def _missing(key: str, repo_files: Optional[List[str]] = None) -> List[str]:
    spec, d = HUB[key], weights_dir(key)
    wanted = spec['files'] if spec['files'] is not None else [f for f in (repo_files or []) if f not in SKIP]
    return [f for f in wanted if not (d / f).is_file()]


def fetch_weights(keys: Optional[List[str]] = None, log: Callable[[str], None] = print) -> Dict[str, str]:
    """Download what is missing for `keys` (default: all). Returns {key: 'ok' | 'downloaded' | error message}."""
    result: Dict[str, str] = {}
    if os.environ.get('KHMER_OCR_NO_DOWNLOAD') == '1':
        return {k: 'download disabled (KHMER_OCR_NO_DOWNLOAD=1)' for k in (keys or HUB)}
    for key in (keys or list(HUB)):
        spec = HUB[key]
        try:
            repo_files = None
            if spec['files'] is None:                                  # whole repo: ask the Hub what it contains
                d = weights_dir(key)
                if all((d / f).is_file() for f in ('model.safetensors', 'config.json', 'tokenizer.json')):
                    result[key] = 'ok'                                 # complete enough: no network needed
                    continue
                from huggingface_hub import HfApi
                repo_files = HfApi().list_repo_files(spec['repo'])
            todo = _missing(key, repo_files)
            if not todo:
                result[key] = 'ok'
                continue
            from huggingface_hub import hf_hub_download
            d = weights_dir(key)
            d.mkdir(parents=True, exist_ok=True)
            for f in todo:
                log(f'[hub] downloading {spec["repo"]}/{f}')
                hf_hub_download(spec['repo'], f, local_dir=str(d))
            result[key] = 'downloaded'
        except Exception as e:                                         # offline, private repo, no huggingface_hub...
            result[key] = f'could not download from {spec["repo"]}: {type(e).__name__}: {e}'
    return result
