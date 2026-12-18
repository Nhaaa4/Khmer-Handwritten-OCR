"""TrOCR: placeholder. The owner of this folder implements it, then it appears in the demo and in evaluate.

Replace the body of `load` and `predict`, delete `status`, and add this model's extra packages to requirements.txt.
Import heavy libraries (torch, transformers, ...) inside `load`, not at the top of the file.
"""
from PIL import Image

from khmer_ocr.base import Recognizer, Status


class TrOCRRecognizer(Recognizer):
    name = 'trocr'
    display_name = 'TrOCR'

    def status(self) -> Status:
        return Status('not_implemented', 'Not implemented yet. See models/trocr/README.md')

    def load(self) -> None:
        raise NotImplementedError('TrOCR is not implemented yet. See models/trocr/README.md')

    def predict(self, image: Image.Image) -> str:
        raise NotImplementedError('TrOCR is not implemented yet. See models/trocr/README.md')
