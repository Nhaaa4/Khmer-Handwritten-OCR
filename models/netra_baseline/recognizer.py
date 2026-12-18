"""Netra-OCR, pretrained baseline: used exactly as published, never trained on our data (zero-shot).

Weights: models/netra_baseline/weights/{model.safetensors, vocab.json}   (NETRA_DIR to override)
Source:  https://huggingface.co/Darayut/khmer-text-recognition
Architecture and preprocessing are copied from notebooks/crnn_ctc_train_kaggle.ipynb (section 5) and match the
author's modeling_khmerocr.py in that repository: CNN + squeeze-excitation -> chunk encoder (48x100 chunks, 16 px overlap)
-> BiLSTM -> Transformer decoder, greedy decoding. The state dict loads with strict=True.
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from khmer_ocr.base import Recognizer, Status

HERE = Path(__file__).resolve().parent
HEIGHT, CHUNK_W, OVERLAP, MAX_W, MAX_LEN = 48, 100, 16, 3000, 160
PAD, UNK, SOS, EOS = 0, 1, 2, 3
REQUIRED = ['model.safetensors', 'vocab.json']


def _dir() -> Path:
    return Path(os.environ.get('NETRA_DIR', HERE / 'weights')).expanduser()


def _build(vocab_size):
    import torch
    import torch.nn as nn

    class SequenceSE(nn.Module):
        def __init__(self, channels, reduction=16):
            super().__init__()
            self.fc = nn.Sequential(nn.Conv1d(channels, channels // reduction, 1), nn.ReLU(inplace=True),
                                    nn.Conv1d(channels // reduction, channels, 1), nn.Sigmoid())

        def forward(self, x):
            b, c, h, w = x.size()
            return x * self.fc(torch.mean(x, dim=2).view(b, c, w)).view(b, c, 1, w)

    class FeatureExtractor(nn.Module):
        def __init__(self):
            super().__init__()
            block = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(True))
            self.conv1, self.pool1 = block(1, 64), nn.MaxPool2d(2, 2)
            self.conv2, self.pool2 = block(64, 128), nn.MaxPool2d(2, 2)
            self.conv3, self.conv4, self.se3 = block(128, 256), block(256, 256), SequenceSE(256)
            self.pool3 = nn.MaxPool2d((2, 1), (2, 1))
            self.conv5, self.conv6, self.se4 = block(256, 512), block(512, 512), SequenceSE(512)
            self.pool4 = nn.MaxPool2d((2, 1), (2, 1))
            self.conv7, self.bn7, self.relu7, self.se5 = nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True), SequenceSE(512)
            self.final_pool = nn.AdaptiveAvgPool2d((2, 32))

        def forward(self, x):
            x = self.pool1(self.conv1(x))
            x = self.pool2(self.conv2(x))
            x = self.pool3(self.se3(self.conv4(self.conv3(x))))
            x = self.pool4(self.se4(self.conv6(self.conv5(x))))
            return self.final_pool(self.se5(self.relu7(self.bn7(self.conv7(x)))))

    class PatchEncoder(nn.Module):
        def __init__(self, in_channels, emb_dim, max_patches=256):
            super().__init__()
            self.proj = nn.Conv2d(in_channels, emb_dim, kernel_size=(2, 1), stride=(2, 1))
            self.pos_emb = nn.Parameter(torch.zeros(max_patches, emb_dim))

        def forward(self, f):
            x = self.proj(f)
            return x.flatten(2).transpose(1, 2) + self.pos_emb[:x.shape[2] * x.shape[3]].unsqueeze(0)

    class Decoder(nn.Module):
        def __init__(self, vocab_size, emb_dim, nhead, num_layers, max_len=256):
            super().__init__()
            self.tok_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
            layer = nn.TransformerDecoderLayer(emb_dim, nhead, dim_feedforward=emb_dim * 4, dropout=0.1)
            self.decoder = nn.TransformerDecoder(layer, num_layers)
            self.pos_emb = nn.Parameter(torch.zeros(max_len, emb_dim))
            self.out_proj = nn.Linear(emb_dim, vocab_size)

        def forward(self, tokens, memory, memory_pad_mask):
            b, t = tokens.shape
            x = (self.tok_emb(tokens) + self.pos_emb[:t].unsqueeze(0)).transpose(0, 1)
            causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tokens.device), diagonal=1)
            out = self.decoder(x, memory.transpose(0, 1), tgt_mask=causal, tgt_key_padding_mask=(tokens == PAD),
                               memory_key_padding_mask=memory_pad_mask)
            return self.out_proj(out.transpose(0, 1))

    class NetraOCR(nn.Module):
        def __init__(self, vocab_size, emb_dim=384, nhead=8, enc_layers=2, dec_layers=2, max_global_len=4096):
            super().__init__()
            self.cnn = FeatureExtractor()
            self.patch = PatchEncoder(512, emb_dim)
            layer = nn.TransformerEncoderLayer(emb_dim, nhead, dim_feedforward=1024, dropout=0.1, activation='relu')
            self.enc = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
            self.global_pos = nn.Parameter(torch.zeros(max_global_len, emb_dim))
            self.context_bilstm = nn.LSTM(emb_dim, emb_dim // 2, 1, batch_first=True, bidirectional=True)
            self.dec = Decoder(vocab_size, emb_dim, nhead, dec_layers)

        def encode(self, chunks):
            enc = self.enc(self.patch(self.cnn(chunks)).transpose(0, 1).contiguous()).transpose(0, 1)
            memory = enc.reshape(1, -1, enc.size(-1))
            t = min(memory.size(1), self.global_pos.size(0))
            memory = memory[:, :t] + self.global_pos[:t].unsqueeze(0)
            memory, _ = self.context_bilstm(memory)
            return memory, torch.zeros(memory.shape[:2], dtype=torch.bool, device=memory.device)

    return NetraOCR(vocab_size)


class NetraRecognizer(Recognizer):
    name = 'netra'
    display_name = 'Netra-OCR (pretrained baseline)'

    def status(self) -> Status:
        d = _dir()
        missing = [str(d / f) for f in REQUIRED if not (d / f).is_file()]
        if missing:
            return Status('unavailable', 'Weights are missing. See models/netra_baseline/README.md', missing)
        for pkg in ('torch', 'safetensors'):
            try:
                __import__(pkg)
            except ImportError:
                return Status('unavailable', f'Python package missing: {pkg}. Run: pip install -r models/netra_baseline/requirements.txt', [pkg])
        return Status('ready')

    def load(self) -> None:
        import torch
        from safetensors.torch import load_file
        d = _dir()
        vocab = json.loads((d / 'vocab.json').read_text(encoding='utf-8'))
        self.id2tok = {i: t for t, i in vocab.items()}
        self.device = torch.device(os.environ.get('DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))
        model = _build(len(vocab))
        model.load_state_dict(load_file(str(d / 'model.safetensors')))       # strict: every weight must fit
        self.model = model.to(self.device).eval()

    def _chunks(self, img: Image.Image):
        import torch
        import torch.nn.functional as F
        w, h = img.size
        new_w = min(MAX_W, max(10, int(w * HEIGHT / h)))
        img = img.resize((new_w, HEIGHT), Image.BILINEAR)
        x = ((torch.from_numpy(np.asarray(img, dtype=np.float32)) / 255.0 - 0.5) / 0.5).unsqueeze(0)   # paper +1, ink -1
        chunks, start = [], 0
        while start < new_w:
            chunk = x[:, :, start:start + CHUNK_W]
            if chunk.shape[2] < CHUNK_W:
                chunk = F.pad(chunk, (0, CHUNK_W - chunk.shape[2], 0, 0), value=1.0)
            chunks.append(chunk)
            start += CHUNK_W - OVERLAP
        return torch.stack(chunks)

    def predict(self, image: Image.Image) -> str:
        import torch
        self.ensure_loaded()
        with self._lock, torch.no_grad():
            memory, mask = self.model.encode(self._chunks(image.convert('L')).to(self.device))
            ys = torch.tensor([[SOS]], device=self.device)
            for _ in range(MAX_LEN):
                nxt = self.model.dec(ys, memory, mask)[:, -1].argmax(-1)
                ys = torch.cat([ys, nxt[:, None]], dim=1)
                if nxt.item() == EOS:
                    break
            return ''.join(self.id2tok.get(t, '') for t in ys[0, 1:].tolist() if t not in (PAD, UNK, SOS, EOS))
