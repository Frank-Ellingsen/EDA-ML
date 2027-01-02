"""Documents as pictures: PDF pages and images, with their text and the places where a word is found. Nothing leaves this machine."""
from __future__ import annotations

import io
import threading
import warnings
from pathlib import Path

import pandas as pd
import pypdfium2
from PIL import Image, ImageDraw, ImageOps

PDF, PICTURES = ("pdf",), ("png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp", "gif")
TYPES = PDF + PICTURES
WIDE, THUMB = 1600, 220                # pixels across a page on screen and a small one
TALLEST = 6000                         # pixels. A very long page is made narrower, so that it does not fill the memory
MOST_PIXELS = 120_000_000              # an image above this takes more than 350 MB in memory
MARK = (255, 200, 0, 110)
PDFIUM = threading.RLock()             # PDFium can only do one thing at a time, and each browser tab runs in its own thread


class Locked(ValueError):
    """The PDF needs a password, or the one given is wrong."""


def is_pdf(data: bytes) -> bool:
    """Judged from the content: a file can have the wrong ending."""
    return b"%PDF-" in data[:1024]


def _pdf(data: bytes, password: str | None):
    try:
        return pypdfium2.PdfDocument(data, password=password or None)
    except pypdfium2.PdfiumError as e:
        if getattr(e, "err_code", None) == pypdfium2.raw.FPDF_ERR_PASSWORD:
            raise Locked("The PDF is locked with a password.") from e
        raise ValueError("The file could not be read as a PDF. It may be damaged.") from e


def _image(data: bytes) -> Image.Image:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)        # the size is checked here
            im = Image.open(io.BytesIO(data))
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
        raise ValueError("The file could not be read as an image. It may be damaged, or of another type than its name says.") from e
    if im.width * im.height > MOST_PIXELS:
        raise ValueError(f"The image has {im.width:,} × {im.height:,} pixels, which is too large to show. Make it smaller first.")
    return im


def about(data: bytes, password: str | None = None) -> dict:
    """kind, number of pages, and the text and size of each page. The size of a PDF page is in millimetres, of an image in pixels."""
    if not is_pdf(data):
        im = _image(data)
        sizes = []
        for i in range(getattr(im, "n_frames", 1) if im.format != "GIF" else 1):   # the frames of a GIF are an animation, not pages
            im.seek(i)
            sizes.append(ImageOps.exif_transpose(im).size if i == 0 else im.size)
        return {"kind": im.format or "Image", "unit": "pixels", "pages": len(sizes), "sizes": sizes, "text": [""] * len(sizes)}
    with PDFIUM:
        pdf = _pdf(data, password)
        try:
            sizes, text = [], []
            for i in range(len(pdf)):
                page = pdf[i]
                sizes.append(tuple(round(v * 25.4 / 72) for v in page.get_size()))
                words = page.get_textpage()
                text.append(words.get_text_bounded().replace("\r\n", "\n").replace("\ufffe", "-").strip())
                words.close()
                page.close()
        finally:
            pdf.close()
    if not sizes:
        raise ValueError("The PDF has no pages.")
    return {"kind": "PDF", "unit": "mm", "pages": len(sizes), "sizes": sizes, "text": text}


def _plain(im: Image.Image) -> Image.Image:
    """Any kind of image as RGB. Transparent parts become white, and 16-bit scans keep their light and dark."""
    if im.mode in ("I", "F", "I;16", "I;16B", "I;16L"):
        im = im.convert("F")
        low, high = im.getextrema()
        return im.point(lambda v: v * (255 / ((high - low) or 1)) - low * 255 / ((high - low) or 1)).convert("L").convert("RGB")
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
    return im.convert("RGB")


def picture(data: bytes, page: int, wide: int = WIDE, word: str = "", password: str | None = None) -> bytes:
    """Page number `page`, counted from 1, as a PNG. Every place where `word` is found is marked."""
    if not is_pdf(data):
        im = _image(data)
        try:
            im.seek(page - 1)
            im = _plain(ImageOps.exif_transpose(im))
        except (OSError, SyntaxError) as e:
            raise ValueError("The image is damaged, and cannot be shown.") from e
        im.thumbnail((wide, TALLEST))                                            # never made larger than it is
    else:
        with PDFIUM:
            pdf = _pdf(data, password)
            try:
                p = pdf[page - 1]
                w, h = p.get_size()
                made = p.render(scale=min(wide / w, TALLEST / h))
                im = made.to_pil().convert("RGB")
                if word.strip():
                    im = _marked(im, p, made.get_posconv(p), word.strip())
                made.close()
            finally:
                pdf.close()
    out = io.BytesIO()
    im.save(out, "PNG")
    return out.getvalue()


def _marked(im: Image.Image, page, place, word: str) -> Image.Image:
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    pen, text = ImageDraw.Draw(over), page.get_textpage()
    look = text.search(word)
    while (hit := look.get_next()) is not None:
        for i in range(text.count_rects(*hit)):
            left, bottom, right, top = text.get_rect(i)
            (x1, y1), (x2, y2) = place.to_bitmap(left, top), place.to_bitmap(right, bottom)
            pen.rectangle((min(x1, x2) - 2, min(y1, y2) - 2, max(x1, x2) + 2, max(y1, y2) + 2), fill=MARK)
    look.close()
    text.close()
    return Image.alpha_composite(im.convert("RGBA"), over).convert("RGB")


def hits(data: bytes, word: str, password: str | None = None) -> dict:
    """page -> how many times the word is there. The same search as the marks, so the numbers agree with the picture."""
    out: dict = {}
    if not word.strip() or not is_pdf(data):
        return out
    with PDFIUM:
        pdf = _pdf(data, password)
        try:
            for i in range(len(pdf)):
                text = pdf[i].get_textpage()
                look, n = text.search(word.strip()), 0
                while look.get_next() is not None:
                    n += 1
                look.close()
                text.close()
                if n:
                    out[i + 1] = n
        finally:
            pdf.close()
    return out


def as_table(name: str, text: list) -> pd.DataFrame:
    """One row per page with text, for Text analysis and the other pages."""
    return pd.DataFrame([{"Document": name, "Page": i, "Words": len(t.split()), "Text": " ".join(t.split())} for i, t in enumerate(text, 1) if t])


def on_this_machine(*folders) -> list:
    """Documents directly in the folders, by name."""
    return sorted((p for f in map(Path, folders) if f.is_dir() for p in f.glob("*") if p.suffix.lower().lstrip(".") in TYPES and not p.name.startswith("~$")), key=lambda p: p.name.casefold())
