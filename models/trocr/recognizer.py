"""TrOCR: a ViT encoder + Transformer decoder (VisionEncoderDecoderModel), fine-tuned on Khmer handwriting. One text line per image.

Files needed (see README.md in this folder):
  weights/   config.json, model.safetensors, tokenizer.json, tokenizer_config.json, processor_config.json, generation_config.json
             (TROCR_DIR to override)
"""
import os
from pathlib import Path

from PIL import Image

from khmer_ocr.base import Prediction, Recognizer, Status

HERE = Path(__file__).resolve().parent
REQUIRED = ['config.json', 'model.safetensors', 'tokenizer.json']
PROCESSOR_FILES = ('processor_config.json', 'preprocessor_config.json')   # new / old transformers naming
NUM_BEAMS = 4
MAX_LEN = 128


def _dir() -> Path:
    return Path(os.environ.get('TROCR_DIR', HERE / 'weights')).expanduser()


class TrOCRRecognizer(Recognizer):
    name = 'trocr'
    display_name = 'TrOCR (fine-tuned)'

    def status(self) -> Status:
        d = _dir()
        missing = [str(d / f) for f in REQUIRED if not (d / f).is_file()]
        if not any((d / f).is_file() for f in PROCESSOR_FILES):
            missing.append(str(d / PROCESSOR_FILES[0]))
        if missing:
            return Status('unavailable', 'Required files are missing. See models/trocr/README.md', missing)
        for pkg in ('torch', 'transformers'):
            try:
                __import__(pkg)
            except ImportError:
                return Status('unavailable', f'Python package missing: {pkg}. Run: pip install -r models/trocr/requirements.txt', [pkg])
        return Status('ready')

    def load(self) -> None:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        d = _dir()
        self._torch = torch
        self._device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
        self._proc = TrOCRProcessor.from_pretrained(str(d))
        self._model = VisionEncoderDecoderModel.from_pretrained(str(d)).to(self._device).eval()

    def _generate(self, image: Image.Image):
        px = self._proc(images=image.convert('RGB'), return_tensors='pt').pixel_values.to(self._device)
        with self._torch.no_grad():
            out = self._model.generate(px, num_beams=NUM_BEAMS, max_length=MAX_LEN,
                                       output_scores=True, return_dict_in_generate=True)
        text = self._proc.batch_decode(out.sequences, skip_special_tokens=True)[0]
        conf = None
        if getattr(out, 'sequences_scores', None) is not None:
            conf = float(self._torch.exp(out.sequences_scores[0]))   # length-normalised sequence probability
        return text, conf

    def predict(self, image: Image.Image) -> str:
        return self._generate(image)[0]

    def predict_detailed(self, image: Image.Image) -> Prediction:
        text, conf = self._generate(image)
        return Prediction(text, conf)
