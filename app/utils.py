"""Helpers used only by the Streamlit demo: upload validation and DOCX export."""
import io
from dataclasses import dataclass

from docx import Document
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_FORMATS = {'PNG', 'JPEG'}
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


# ---------------------------------------------------------------- upload validation
class InvalidImage(ValueError):
    """The upload is not an acceptable image. The message is safe to show to the user."""


@dataclass
class LoadedImage:
    pil: Image.Image          # RGB, EXIF-rotated, alpha flattened onto white
    width: int
    height: int
    format: str               # PNG / JPEG
    raw: bytes


def load_upload(raw: bytes) -> LoadedImage:
    if not raw:
        raise InvalidImage('The uploaded file is empty.')
    if len(raw) > MAX_UPLOAD_BYTES:
        raise InvalidImage(f'The image is larger than {MAX_UPLOAD_BYTES // 1024 // 1024} MB.')
    try:
        img = Image.open(io.BytesIO(raw))
        fmt = img.format
        if fmt not in ALLOWED_FORMATS:
            raise InvalidImage('Only PNG and JPG/JPEG images are supported.')
        img.load()
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise InvalidImage('That file could not be read as a PNG or JPG image.')
    img = ImageOps.exif_transpose(img)
    if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
        rgba = img.convert('RGBA')
        bg = Image.new('RGB', rgba.size, (255, 255, 255))   # transparent pixels become paper, not black
        bg.paste(rgba, mask=rgba.split()[3])
        img = bg
    else:
        img = img.convert('RGB')
    return LoadedImage(img, img.width, img.height, fmt, raw)


# ---------------------------------------------------------------- DOCX export
def to_docx(text: str, title: str = 'Khmer OCR result') -> bytes:
    doc = Document()
    doc.add_heading(title[:200], level=1)
    for line in text.split('\n'):
        doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
