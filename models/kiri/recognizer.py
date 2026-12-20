"""Kiri-OCR fine-tuned on the class dataset (transformer encoder + CTC head + autoregressive decoder, beam search).

Fine-tuned from `mrrtmob/kiri-ocr`. Uses the `kiri-ocr` package (version pinned in requirements.txt, installed with --no-deps) for the
architecture and decoding. Preprocessing is copied from notebooks/kiri_04_evaluate.ipynb.
Weights: models/kiri/weights/{model.safetensors, model_meta.json, vocab.json}   (KIRI_DIR to override)
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image

from khmer_ocr.base import Recognizer, Status

HERE = Path(__file__).resolve().parent
REQUIRED = ['model.safetensors', 'model_meta.json', 'vocab.json']
DECODE = 'beam'            # 'ctc' (fast) | 'decoder' | 'beam' (best, chosen in training: results/best.json)


def _dir() -> Path:
    return Path(os.environ.get('KIRI_DIR', HERE / 'weights')).expanduser()


class KiriRecognizer(Recognizer):
    name = 'kiri'
    display_name = 'Kiri-OCR (fine-tuned)'

    def status(self) -> Status:
        d = _dir()
        missing = [str(d / f) for f in REQUIRED if not (d / f).is_file()]
        if missing:
            return Status('unavailable', 'Weights are missing. See models/kiri/README.md', missing)
        for pkg in ('torch', 'cv2', 'kiri_ocr', 'safetensors'):
            try:
                __import__(pkg)
            except ImportError:
                return Status('unavailable', f'Python package missing: {pkg}. Run: pip install -r requirements.txt', [pkg])
        return Status('ready')

    def load(self) -> None:
        import torch
        from kiri_ocr import OCR
        device = os.environ.get('DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
        OCR._model_cache.clear()
        self.ocr = OCR(model_path=str(_dir() / 'model.safetensors'), device=device, decode_method=DECODE,
                       use_fp16=False, verbose=False)
        self.ocr.model.eval()
        if (self.ocr.cfg.ENC_HEADS, self.ocr.cfg.DEC_HEADS) != (8, 8):
            raise RuntimeError('model_meta.json was not picked up (expected 8 attention heads)')
        self.h, self.w = self.ocr.cfg.IMG_H, self.ocr.cfg.IMG_W

    def _tensor(self, image: Image.Image):
        import cv2
        import torch
        img = np.array(image.convert('L'))
        if img.mean() < 127:                       # light ink on dark paper -> dark on light
            img = 255 - img
        h, w = img.shape
        nw = min(max(1, int(round(w * self.h / h))), self.w)
        img = cv2.resize(img, (nw, self.h), interpolation=cv2.INTER_AREA if h > self.h else cv2.INTER_LINEAR)
        canvas = np.full((self.h, self.w), 128, np.uint8)
        canvas[:, :nw] = img
        return torch.from_numpy(canvas).float().div(255.0).sub(0.5).div(0.5).unsqueeze(0)

    def predict(self, image: Image.Image) -> str:
        import torch
        self.ensure_loaded()
        with self._lock, torch.no_grad():
            return self.ocr.recognize_region(self._tensor(image).unsqueeze(0))[0]
