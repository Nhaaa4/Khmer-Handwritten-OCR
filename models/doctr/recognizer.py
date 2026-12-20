"""docTR CRNN-VGG16-BN (CNN -> BiLSTM -> CTC), trained from scratch on Khmer lines. One text line per image.

Weights: models/doctr/weights/doctr_scratch_best.pth   (DOCTR_DIR to override).
The checkpoint stores the model state, the character vocabulary, max_length and the preprocessing settings,
so nothing else is needed. Preprocessing is copied from the training notebook: grayscale, autocontrast,
height img_h (64) with the aspect ratio kept, width clipped to [min_w, max_w] and padded with white to a multiple of width_multiple, replicated to 3 channels, normalised.
Output is NFC, without zero-width characters, with single spaces.
"""
import os
import unicodedata
from pathlib import Path

from PIL import Image, ImageOps

from khmer_ocr.base import Recognizer, Status

HERE = Path(__file__).resolve().parent
CHECKPOINT = 'doctr_scratch_best.pth'


def _dir() -> Path:
    return Path(os.environ.get('DOCTR_DIR', HERE / 'weights')).expanduser()


def clean(text: str) -> str:
    text = unicodedata.normalize('NFC', text)
    for z in ('\u200b', '\u200c', '\u200d', '\ufeff'):
        text = text.replace(z, '')
    return ' '.join(text.split())


class DocTRRecognizer(Recognizer):
    name = 'doctr'
    display_name = 'docTR CRNN-VGG16 (from scratch)'

    def status(self) -> Status:
        path = _dir() / CHECKPOINT
        if not path.is_file():
            return Status('unavailable', 'Weights are missing. See models/doctr/README.md', [str(path)])
        for pkg in ('torch', 'doctr'):
            try:
                __import__(pkg)
            except ImportError:
                return Status('unavailable', f'Python package missing: {pkg}. Run: pip install -r requirements.txt', [pkg])
        return Status('ready')

    def load(self) -> None:
        os.environ.setdefault('USE_TORCH', '1')
        import torch
        from doctr.models import crnn_vgg16_bn
        ck = torch.load(_dir() / CHECKPOINT, map_location='cpu', weights_only=False)
        h = ck['preprocess']['img_h']                         # 64 for the current checkpoint (32 for the first run)
        model = crnn_vgg16_bn(pretrained=False, pretrained_backbone=False, vocab=ck['vocab'], input_shape=(3, h, 128))
        model.max_length = ck['max_length']
        model.load_state_dict(ck['model_state'])
        self._torch = torch
        self._model = model.eval()
        self._p = ck['preprocess']
        self._mean = torch.tensor(self._p['mean']).view(3, 1, 1)
        self._std = torch.tensor(self._p['std']).view(3, 1, 1)

    def _prepare(self, image: Image.Image):
        import numpy as np
        p = self._p
        im = ImageOps.autocontrast(image.convert('L'), cutoff=p['autocontrast_cutoff_percent'])
        w = int(min(p['max_w'], max(p['min_w'], round(im.width * p['img_h'] / im.height))))
        im = im.resize((w, p['img_h']), Image.LANCZOS)
        m = p.get('width_multiple', 1)                          # pad on the right with white up to a multiple of m
        if m > 1 and im.width % m:
            padded = Image.new('L', (im.width + m - im.width % m, im.height), 255)
            padded.paste(im, (0, 0))
            im = padded
        t = self._torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).unsqueeze(0).repeat(3, 1, 1)
        return ((t - self._mean) / self._std).unsqueeze(0)

    def predict(self, image: Image.Image) -> str:
        with self._torch.no_grad():
            out = self._model(self._prepare(image))
        return clean(out['preds'][0][0])
