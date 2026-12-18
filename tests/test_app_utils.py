"""Demo helpers: upload validation, difference marking, DOCX export."""
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from utils import InvalidImage, load_upload, to_docx  # noqa: E402


def img_bytes(fmt='PNG', mode='RGB', size=(32, 16), color='white'):
    buf = io.BytesIO(); Image.new(mode, size, color).save(buf, fmt); return buf.getvalue()


@pytest.mark.parametrize('raw', [b'', b'not an image', img_bytes('GIF')])
def test_bad_uploads_rejected(raw):
    with pytest.raises(InvalidImage):
        load_upload(raw)


def test_oversize_upload_rejected():
    with pytest.raises(InvalidImage, match='larger'):
        load_upload(b'x' * (10 * 1024 * 1024 + 1))


def test_png_and_jpeg_accepted_and_transparent_becomes_white():
    assert load_upload(img_bytes('PNG')).format == 'PNG' and load_upload(img_bytes('JPEG')).format == 'JPEG'
    assert load_upload(img_bytes('PNG', 'RGBA', color=(0, 0, 0, 0))).pil.getpixel((0, 0)) == (255, 255, 255)


def test_docx_export():
    assert to_docx('ក\nខ')[:2] == b'PK'
