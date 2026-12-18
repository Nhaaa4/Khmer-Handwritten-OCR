# Standalone inference for the Khmer SVTRv2 recognizer exported by the training notebook.
# Requires an OpenOCR checkout (for openrec) on disk: KhmerSVTRv2Recognizer(export_dir, openocr_dir).
import json, math, sys, types
from pathlib import Path
import numpy as np, cv2, torch, yaml
from PIL import Image

class KhmerSVTRv2Recognizer:
    def __init__(self, export_dir, openocr_dir, device=None):
        d = Path(export_dir)
        if str(openocr_dir) not in sys.path:
            sys.path.insert(0, str(openocr_dir))
        from openrec.modeling import build_model
        self.itos = json.loads((d / 'vocab.json').read_text(encoding='utf-8'))['itos']
        self.pp = json.loads((d / 'preprocess.json').read_text())
        self.model = build_model(yaml.safe_load((d / 'architecture.yaml').read_text()))
        neck = self.model.decoder.svtr_encoder
        neck.pool_h_2 = types.MethodType(lambda self_, x: x.mean(dim=2, keepdim=True), neck)
        self.model.load_state_dict(torch.load(d / 'model_state_dict.pt', map_location='cpu', weights_only=True), strict=True)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model.to(self.device).eval()

    def preprocess(self, path):
        p = self.pp
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if p['grayscale'] else cv2.IMREAD_COLOR)
        if img is None:
            img = np.array(Image.open(path).convert('L' if p['grayscale'] else 'RGB'))
        elif not p['grayscale']:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if p['autocontrast']:
            a, b = np.percentile(img, p['autocontrast_percentiles'])
            if b - a >= 10:
                img = np.clip((img.astype(np.float32) - a) * (255.0 / (b - a)), 0, 255).astype(np.uint8)
        h, w = img.shape[:2]
        m = p['width_multiple']
        tw = int(min(int(math.ceil(max(p['img_h'] * w / max(h, 1), p['min_w'], 0) / m) * m), p['max_w']))
        img = cv2.resize(img, (tw, p['img_h']), interpolation=cv2.INTER_AREA if h > p['img_h'] else cv2.INTER_CUBIC)
        x = torch.from_numpy(img).float().div_(255.0).sub_(0.5).div_(0.5)
        return x.unsqueeze(0).expand(3, -1, -1).contiguous() if x.ndim == 2 else x.permute(2, 0, 1).contiguous()

    @torch.no_grad()
    def __call__(self, paths, batch_size=16):
        out = []
        for s in range(0, len(paths), batch_size):
            xs = [self.preprocess(p) for p in paths[s:s + batch_size]]
            W = max(x.shape[-1] for x in xs)
            batch = torch.full((len(xs), 3, self.pp['img_h'], W), self.pp['pad_value'])
            for k, x in enumerate(xs):
                batch[k, :, :, :x.shape[-1]] = x
            probs = self.model(batch.to(self.device))           # eval mode: softmax over the Khmer vocabulary
            conf, idx = probs.max(-1)
            for k, x in enumerate(xs):
                L = x.shape[-1] // self.pp['time_stride']
                seq, c = idx[k, :L].cpu().numpy(), conf[k, :L].cpu().numpy()
                keep = np.ones(L, bool); keep[1:] = seq[1:] != seq[:-1]; keep &= seq != 0
                out.append((''.join(self.itos[i] for i in seq[keep]), float(c[keep].mean()) if keep.any() else 0.0))
        return out
