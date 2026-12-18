"""The interface every model implements (models/<name>/recognizer.py). Used by evaluate.py and the demo app."""
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

from PIL import Image


@dataclass
class Prediction:
    text: str
    confidence: Optional[float] = None      # None = the model does not provide a meaningful confidence


@dataclass
class Status:
    state: str                                # ready | unavailable | not_implemented | error
    detail: str = ''
    missing: List[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.state == 'ready'


class Recognizer(ABC):
    """Reads ONE line of handwriting from an image.

    Required: `name`, `load()`, `predict(image) -> str`.
    Optional: `status()` (cheap check that the files/packages exist, without loading weights)
              and `predict_detailed()` (when the model can also return a confidence).
    """
    name: str = ''                 # registry key, e.g. "svtrv2"
    display_name: str = ''         # shown in the demo

    def __init__(self):
        self._lock = threading.Lock()
        self._loaded = False

    @abstractmethod
    def load(self) -> None:
        """Load weights. Called once before predict."""

    @abstractmethod
    def predict(self, image: Image.Image) -> str:
        """RGB PIL image of one text line -> recognised text."""

    def predict_detailed(self, image: Image.Image) -> Prediction:
        return Prediction(self.predict(image))

    def status(self) -> Status:
        return Status('ready')

    # -- helpers shared by all models -------------------------------------------------
    def ensure_loaded(self) -> None:
        with self._lock:
            if not self._loaded:
                self.load()
                self._loaded = True

    @property
    def label(self) -> str:
        return self.display_name or self.name
