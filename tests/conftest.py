"""Tests must never download model weights."""
import os

os.environ.setdefault("KHMER_OCR_NO_DOWNLOAD", "1")
