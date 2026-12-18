"""SVTRv2 (CTC): the pretrained OpenOCR checkpoint, fine-tuned on our Khmer handwriting data. Reads one text line per image.

Files needed (see README.md in this folder):
  weights/   model_state_dict.pt, vocab.json, preprocess.json, architecture.yaml   (SVTRV2_DIR to override)
  OpenOCR/   clone of github.com/Topdu/OpenOCR at the pinned commit               (OPENOCR_DIR to override)
"""
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

from khmer_ocr.base import Prediction, Recognizer, Status

HERE = Path(__file__).resolve().parent
REQUIRED = ['model_state_dict.pt', 'vocab.json', 'preprocess.json', 'architecture.yaml']


def _dirs():
    return (Path(os.environ.get('SVTRV2_DIR', HERE / 'weights')).expanduser(),
            Path(os.environ.get('OPENOCR_DIR', HERE / 'OpenOCR')).expanduser())


def preprocess(pil: Image.Image, pp: dict) -> np.ndarray:
    """RGB PIL image -> float32 (3, H, W) in [-1, 1]. Mirrors the training notebook (preprocess.json)."""
    import cv2
    img = np.array(pil.convert('L' if pp['grayscale'] else 'RGB'))
    if pp['autocontrast']:
        lo, hi = np.percentile(img, pp['autocontrast_percentiles'])
        if hi - lo >= 10:
            img = np.clip((img.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    m = pp['width_multiple']
    width = int(min(int(math.ceil(max(pp['img_h'] * w / max(h, 1), pp['min_w']) / m) * m), pp['max_w']))
    img = cv2.resize(img, (width, pp['img_h']), interpolation=cv2.INTER_AREA if h > pp['img_h'] else cv2.INTER_CUBIC)
    x = (img.astype(np.float32) / 255.0 - 0.5) / 0.5
    return np.repeat(x[None], 3, 0) if x.ndim == 2 else x.transpose(2, 0, 1)


class SVTRv2Recognizer(Recognizer):
    name = 'svtrv2'
    display_name = 'SVTRv2 (fine-tuned)'

    def status(self) -> Status:
        weights, openocr = _dirs()
        missing = [str(weights / f) for f in REQUIRED if not (weights / f).is_file()]
        if not (openocr / 'openrec').is_dir():
            missing.append(f'{openocr}/openrec  (git clone https://github.com/Topdu/OpenOCR, see README.md)')
        if missing:
            return Status('unavailable', 'Required files are missing.', missing)
        for pkg in ('torch', 'yaml', 'cv2'):
            try:
                __import__(pkg)
            except ImportError:
                return Status('unavailable', f'Python package missing: {pkg}. Run: pip install -r models/svtrv2/requirements.txt', [pkg])
        return Status('ready')

    def load(self) -> None:
        import torch
        import yaml
        weights, openocr = _dirs()
        if str(openocr) not in sys.path:
            sys.path.insert(0, str(openocr))
        from openrec.modeling import build_model
        self.itos = json.loads((weights / 'vocab.json').read_text(encoding='utf-8'))['itos']
        self.pp = json.loads((weights / 'preprocess.json').read_text())
        model = build_model(yaml.safe_load((weights / 'architecture.yaml').read_text()))
        neck = model.decoder.svtr_encoder      # same patch the training notebook applied before exporting
        neck.pool_h_2 = types.MethodType(lambda self_, x: x.mean(dim=2, keepdim=True), neck)
        model.load_state_dict(torch.load(weights / 'model_state_dict.pt', map_location='cpu', weights_only=True), strict=True)
        self.device = torch.device(os.environ.get('DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = model.to(self.device).eval()

    def predict_detailed(self, image: Image.Image) -> Prediction:
        import torch
        self.ensure_loaded()
        with self._lock:
            x = torch.from_numpy(preprocess(image, self.pp))[None].to(self.device)   # batch of 1: no padding
            with torch.no_grad():
                probs = self.model(x)[0].cpu().numpy()                               # softmax over the Khmer vocabulary
        steps = min(x.shape[-1] // self.pp['time_stride'], len(probs))
        conf, idx = probs.max(-1)[:steps], probs.argmax(-1)[:steps]
        keep = np.ones(steps, bool)
        keep[1:] = idx[1:] != idx[:-1]          # CTC: collapse repeats ...
        keep &= idx != 0                        # ... then drop blanks
        text = ''.join(self.itos[i] for i in idx[keep])
        # mean probability of the emitted characters: uncalibrated, reads high even when characters are wrong
        return Prediction(text, float(conf[keep].mean()) if keep.any() else None)

    def predict(self, image: Image.Image) -> str:
        return self.predict_detailed(image).text
