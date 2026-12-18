"""CRNN + CTC (CNN -> 2-layer BiLSTM -> CTC), decoded with beam search and a character language model.

Architecture, preprocessing and decoding are copied from notebooks/crnn_ctc_train_kaggle.ipynb.
Weights: models/crnn_ctc/weights/best.pt   (CRNN_DIR to override). Holds the state dict, the character list and the image height.

Decoding: CTC prefix beam search with a 6-gram character language model (alpha 0.5, beta 2.0, chosen on validation).
The notebook built the language model from the class training lines PLUS three extra public datasets. Those are not
available here, so the language model is built from the class training split only (data/train). If data/train is
missing the model falls back to greedy decoding, and its name in the demo says so.
"""
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from khmer_ocr.base import Recognizer, Status

HERE = Path(__file__).resolve().parent
ALPHA, BETA = 0.5, 2.0                     # results/results.json
MAX_WIDTH = 1024


def _weights() -> Path:
    return Path(os.environ.get('CRNN_DIR', HERE / 'weights')).expanduser() / 'best.pt'


def clean(text: str) -> str:
    """Unicode NFC, no zero-width characters, single spaces (same as the notebook)."""
    import unicodedata
    text = unicodedata.normalize('NFC', text)
    for z in ('\u200b', '\u200c', '\u200d', '\ufeff'):
        text = text.replace(z, '')
    return ' '.join(text.split())


def _train_texts():
    from khmer_ocr.data import DATA_DIR
    meta = DATA_DIR / 'train' / 'metadata.csv'
    if not meta.is_file():
        return None
    import csv
    with open(meta, encoding='utf-8', newline='') as f:
        return [clean(r['text']) for r in csv.DictReader(f)]


class CharLM:
    """Guesses the next character from the previous ones (Witten-Bell smoothed n-gram)."""

    def __init__(self, texts, order=6):
        self.order = order
        self.counts = defaultdict(Counter)
        for text in texts:
            padded = '\x02' * (order - 1) + text
            for i in range(order - 1, len(padded)):
                for n in range(order):
                    self.counts[padded[i - n:i]][padded[i]] += 1
        self.totals = {context: sum(c.values()) for context, c in self.counts.items()}
        self.memory = {}

    def log_prob(self, prefix, char):
        context = ('\x02' * self.order + prefix[-self.order:])[-(self.order - 1):]
        if (context, char) not in self.memory:
            p = 1.0 / (len(self.counts['']) + 1)
            for n in range(self.order):
                seen = self.counts.get(context[len(context) - n:])
                if not seen:
                    break
                total = self.totals[context[len(context) - n:]]
                p = (seen[char] + len(seen) * p) / (total + len(seen))
            self.memory[context, char] = math.log(p)
        return self.memory[context, char]


def _add_logs(a, b):
    if a < b:
        a, b = b, a
    return a if b == -math.inf else a + math.log1p(math.exp(b - a))


def beam_decode(log_probs, chars, lm, alpha, beta, width=16, top=8):
    """CTC prefix beam search. alpha = trust in the language model, beta = bonus per character."""
    char_id = {c: k for k, c in enumerate(chars, 1)}
    beams = {'': (0.0, -math.inf)}          # text -> (score ending in blank, score ending in a character)
    lm_score = {'': 0.0}
    for row in log_probs:
        if row[0] > -0.001:
            beams = {t: (_add_logs(b, c) + float(row[0]), -math.inf) for t, (b, c) in beams.items()}
            continue
        likely = [(int(k), float(row[k])) for k in np.argsort(row)[-top:] if k and row[k] > -9]
        new = defaultdict(lambda: [-math.inf, -math.inf])
        for text, (blank, char) in beams.items():
            total = _add_logs(blank, char)
            same = new[text]
            same[0] = _add_logs(same[0], total + float(row[0]))
            if text:
                same[1] = _add_logs(same[1], char + float(row[char_id[text[-1]]]))
            for k, p in likely:
                c = chars[k - 1]
                longer = text + c
                before = blank if text and c == text[-1] else total
                if before == -math.inf:
                    continue
                entry = new[longer]
                entry[1] = _add_logs(entry[1], before + p)
                if longer not in lm_score:
                    lm_score[longer] = lm_score[text] + lm.log_prob(text, c)
        best = sorted(new, key=lambda t: _add_logs(*new[t]) + alpha * lm_score[t] + beta * len(t), reverse=True)
        beams = {t: tuple(new[t]) for t in best[:width]}
    return max(beams, key=lambda t: _add_logs(*beams[t]) + alpha * lm_score[t] + beta * len(t))


class CRNNRecognizer(Recognizer):
    name = 'crnn'
    display_name = 'CRNN-CTC (from scratch)'

    def status(self) -> Status:
        if not _weights().is_file():
            return Status('unavailable', 'Weights are missing. See models/crnn_ctc/README.md', [str(_weights())])
        try:
            import torch  # noqa: F401
        except ImportError:
            return Status('unavailable', 'PyTorch is not installed.', ['torch'])
        self.display_name = 'CRNN-CTC (from scratch, beam + LM)' if (_train_texts() is not None) else 'CRNN-CTC (from scratch, greedy)'
        return Status('ready')

    def load(self) -> None:
        import torch
        import torch.nn as nn

        def block(i, o, pool=None):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True)] + ([nn.MaxPool2d(pool)] if pool else [])

        class CRNN(nn.Module):
            def __init__(self, n_classes):
                super().__init__()
                self.cnn = nn.Sequential(*block(1, 64, (2, 2)), *block(64, 128, (2, 2)), *block(128, 256),
                                         *block(256, 256, (2, 1)), *block(256, 256), *block(256, 256, (2, 1)),
                                         *block(256, 256, (4, 1)))
                self.drop = nn.Dropout(0.3)
                self.rnn = nn.LSTM(256, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.3)
                self.fc = nn.Linear(512, n_classes)

            def forward(self, x):
                features = self.cnn(x).squeeze(2).permute(0, 2, 1)
                out, _ = self.rnn(self.drop(features))
                return self.fc(self.drop(out))

        ckpt = torch.load(_weights(), map_location='cpu', weights_only=True)
        self.chars, self.height = ckpt['chars'], ckpt['height']
        self.device = torch.device(os.environ.get('DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = CRNN(len(self.chars) + 1)
        self.model.load_state_dict(ckpt['model'], strict=True)
        self.model.to(self.device).eval()
        texts = _train_texts()
        self.lm = CharLM(texts) if texts is not None else None

    def _log_probs(self, image: Image.Image):
        import torch
        img = image.convert('L')
        width = max(16, min(MAX_WIDTH, int(img.width * self.height / img.height)))
        img = img.resize((width, self.height), Image.BILINEAR)
        x = 1.0 - torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)       # ink = 1, paper = 0
        # oneDNN fails with "could not create a primitive" on some CPUs/torch builds (seen on Apple Silicon);
        # the plain kernels give the same numbers.
        with torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):
            out = self.model(x[None, None].to(self.device)).log_softmax(-1).float().cpu().numpy()[0]
        return out[:max(1, width // 4)]                                             # one step per 4 pixels

    def predict(self, image: Image.Image) -> str:
        self.ensure_loaded()
        with self._lock:
            lp = self._log_probs(image)
            if self.lm is None:                                                       # greedy fallback
                ids = lp.argmax(-1).tolist()
                return clean(''.join(self.chars[k - 1] for i, k in enumerate(ids) if k and (i == 0 or k != ids[i - 1])))
            return clean(beam_decode(lp, self.chars, self.lm, ALPHA, BETA))
