"""Name -> recognizer. To add a model: create models/<folder>/recognizer.py implementing `Recognizer`,
then add one line to REGISTRY. Recognizers import heavy libraries (torch, transformers...) lazily inside
load(), so one member's missing dependency never breaks another member's model."""
import importlib
import sys
from typing import Dict, List

from .base import Recognizer, Status
from .data import REPO_ROOT

REGISTRY: Dict[str, str] = {
    'netra': 'models.netra_baseline.recognizer:NetraRecognizer',
    'kiri': 'models.kiri.recognizer:KiriRecognizer',
    'trocr': 'models.trocr.recognizer:TrOCRRecognizer',
    'crnn': 'models.crnn_ctc.recognizer:CRNNRecognizer',
    'svtrv2': 'models.svtrv2.recognizer:SVTRv2Recognizer',
    'doctr': 'models.doctr.recognizer:DocTRRecognizer',
}

_instances: Dict[str, Recognizer] = {}


class _Broken(Recognizer):
    """Stands in for a model whose module cannot even be imported, so the app and evaluate can say why."""

    def __init__(self, key: str, reason: str):
        super().__init__()
        self.name, self.display_name, self._reason = key, key, reason

    def status(self) -> Status:
        return Status('error', self._reason)

    def load(self) -> None:
        raise RuntimeError(self._reason)

    def predict(self, image):
        raise RuntimeError(self._reason)


def keys() -> List[str]:
    return list(REGISTRY)


def get_recognizer(key: str) -> Recognizer:
    """The (cached) recognizer for a registry key. Does not load weights."""
    if key not in REGISTRY:
        raise KeyError(f'Unknown model {key!r}. Available: {", ".join(REGISTRY)}')
    if key not in _instances:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))          # makes the top-level `models/` package importable
        module_name, cls_name = REGISTRY[key].split(':')
        try:
            _instances[key] = getattr(importlib.import_module(module_name), cls_name)()
        except Exception as e:
            _instances[key] = _Broken(key, f'Cannot import {module_name}: {type(e).__name__}: {e}')
    return _instances[key]


def all_recognizers() -> List[Recognizer]:
    return [get_recognizer(k) for k in REGISTRY]
