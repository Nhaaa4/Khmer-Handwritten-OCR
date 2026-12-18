"""Read Khmer handwriting from line images with the fine-tuned SVTRv2 model.

Usage (from a terminal):
    python models/svtrv2/predict.py my_line.png
    python models/svtrv2/predict.py photo1.jpg photo2.png some_folder/
    python models/svtrv2/predict.py my_line.png --export models/svtrv2/weights

The model expects ONE line of handwriting per image (a cropped text line),
not a whole page.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPENOCR_URL = 'https://github.com/Topdu/OpenOCR.git'
OPENOCR_COMMIT = '7573a6a7527deae9012a7e0721ecc6f0fb5c3a61'   # same commit the notebook used
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def ensure_openocr(path: Path) -> Path:
    """The model code (openrec) comes from OpenOCR; clone the pinned commit if it is missing."""
    if (path / 'openrec').is_dir():
        return path
    print(f'OpenOCR not found at {path}, cloning it (one time only)...')
    subprocess.run(['git', 'clone', '-q', OPENOCR_URL, str(path)], check=True)
    subprocess.run(['git', '-C', str(path), 'checkout', '-q', OPENOCR_COMMIT], check=True)
    return path


def collect_images(inputs):
    files = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(f for f in p.rglob('*') if f.suffix.lower() in IMAGE_EXTS)
        elif p.is_file():
            files.append(p)
        else:
            print(f'skipping (not found): {p}')
    return files


def main():
    ap = argparse.ArgumentParser(description='Khmer handwriting OCR (fine-tuned SVTRv2)')
    ap.add_argument('images', nargs='+', help='image files and/or folders of images')
    ap.add_argument('--export', default=str(HERE / 'weights'),
                    help='folder with model_state_dict.pt, vocab.json, preprocess.json, ...')
    ap.add_argument('--openocr', default=str(HERE / 'OpenOCR'), help='OpenOCR checkout (cloned if missing)')
    ap.add_argument('--device', default=None, help='cuda / cpu / mps (default: cuda if available, else cpu)')
    args = ap.parse_args()

    export_dir = Path(args.export)
    from khmer_svtrv2_infer import KhmerSVTRv2Recognizer

    files = collect_images(args.images)
    if not files:
        sys.exit('no images to read')

    t0 = time.time()
    rec = KhmerSVTRv2Recognizer(export_dir, ensure_openocr(Path(args.openocr)), device=args.device)
    print(f'model loaded on {rec.device} in {time.time() - t0:.1f}s\n')

    for f in files:
        t = time.time()
        # batch_size=1: no padding, which gave the most accurate results in the notebook
        text, conf = rec([f], batch_size=1)[0]
        print(f'{f.name}\n  text      : {text}\n  confidence: {conf:.3f}   ({(time.time() - t) * 1000:.0f} ms)\n')


if __name__ == '__main__':
    main()
