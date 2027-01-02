"""Documents: pages and images are drawn right, words are marked where they are, and the page copes with bad files."""
import io

import numpy as np
import pytest
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from streamlit.testing.v1 import AppTest

from src import docview as dv
from test_app import clean


def pdf(pages, password=None, rotate=0):
    """A PDF with one line of text per page. None gives a page with a drawing and no text."""
    out = io.BytesIO()
    c = canvas.Canvas(out, pagesize=A4, encrypt=password)
    for t in pages:
        if rotate:
            c.setPageRotation(rotate)
        c.drawString(100, 400, t) if t else c.rect(100, 500, 200, 100, fill=1)
        c.showPage()
    c.save()
    return out.getvalue()


def image(mode="RGB", size=(60, 40), kind="PNG", color=None, **more):
    out = io.BytesIO()
    Image.new(mode, size, color if color is not None else 0).save(out, kind, **more)
    return out.getvalue()


def opened(png):
    return Image.open(io.BytesIO(png)).convert("RGB")


def test_a_pdf_is_read_page_by_page():
    f = dv.about(pdf(["Rent for May", None, "Blåbær og rent"]))
    assert f["pages"] == 3 and f["text"] == ["Rent for May", "", "Blåbær og rent"] and f["sizes"][0] == (210, 297)
    t = dv.as_table("a.pdf", f["text"])
    assert t.Page.tolist() == [1, 3] and t.Words.tolist() == [3, 3]


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_the_mark_lies_on_the_word(rotate):
    data = pdf(["Rent for May"], rotate=rotate)
    plain, marked = (np.asarray(opened(dv.picture(data, 1, 1200, w))).astype(int) for w in ("", "rent"))
    changed = np.argwhere((plain != marked).any(axis=2))
    (top, left), (bottom, right) = changed.min(axis=0), changed.max(axis=0)
    dark = lambda a: (a.sum(axis=2) < 200)
    inside = dark(plain)[top:bottom + 1, left:right + 1].sum()
    assert 0 < inside < dark(plain).sum()                    # covers this word, and not the whole line
    assert (bottom - top) * (right - left) < plain.shape[0] * plain.shape[1] * 0.01
    assert dv.hits(data, "RENT") == {1: 1} and dv.hits(data, "gone") == {} and dv.hits(data, " ") == {}


def test_the_size_has_a_limit():
    out = io.BytesIO()
    c = canvas.Canvas(out, pagesize=(100, 14000))
    c.drawString(10, 100, "x")
    c.save()
    im = opened(dv.picture(out.getvalue(), 1))
    assert im.height <= dv.TALLEST + 1 and im.width > 10


@pytest.mark.parametrize("mode,kind", [("RGB", "PNG"), ("RGBA", "PNG"), ("P", "GIF"), ("L", "JPEG"), ("CMYK", "JPEG"), ("1", "TIFF"), ("I;16", "TIFF"), ("RGB", "WEBP"), ("RGB", "BMP")])
def test_every_kind_of_image(mode, kind):
    data = image(mode, kind=kind)
    assert dv.about(data)["sizes"] == [(60, 40)] and opened(dv.picture(data, 1)).size == (60, 40)


def test_transparent_is_white_and_dark_scans_can_be_read():
    assert opened(dv.picture(image("RGBA", color=(0, 0, 0, 0)), 1)).getpixel((5, 5)) == (255, 255, 255)
    out = io.BytesIO()
    Image.fromarray(np.linspace(1000, 3000, 2400).reshape(40, 60).astype("uint16")).save(out, "TIFF")
    a = np.asarray(opened(dv.picture(out.getvalue(), 1)))
    assert a.min() < 3 and a.max() > 252


def test_a_photo_taken_sideways_is_turned():
    exif = Image.Exif()
    exif[274] = 6
    data = image(kind="JPEG", exif=exif)
    assert dv.about(data)["sizes"] == [(40, 60)] and opened(dv.picture(data, 1)).size == (40, 60)


def test_a_tiff_has_pages():
    out = io.BytesIO()
    a, b = Image.new("RGB", (60, 40), "red"), Image.new("RGB", (30, 50), "blue")
    a.save(out, "TIFF", save_all=True, append_images=[b])
    assert dv.about(out.getvalue())["sizes"] == [(60, 40), (30, 50)]
    assert opened(dv.picture(out.getvalue(), 2)).getpixel((5, 5)) == (0, 0, 255)


def test_bad_files_say_why(monkeypatch):
    for bad in (b"", b"not an image", b"%PDF-1.4 broken"):
        with pytest.raises(ValueError, match="could not be read"):
            dv.about(bad)
    with pytest.raises(dv.Locked):
        dv.about(pdf(["Secret"], password="abc"))
    assert dv.about(pdf(["Secret"], password="abc"), "abc")["text"] == ["Secret"]
    monkeypatch.setattr(dv, "MOST_PIXELS", 100)
    with pytest.raises(ValueError, match="too large"):
        dv.about(image())


# ---- The page ----------------------------------------------------------------
def page(monkeypatch, tmp_path, **files):
    for name, data in files.items():
        (tmp_path / name.replace("__", ".")).write_bytes(data)

    def alone():
        from src.ui import documents_page
        documents_page.render()
    monkeypatch.setattr(dv, "on_this_machine", lambda *a: sorted(p for p in tmp_path.glob("*") if p.is_file()))
    return clean(AppTest.from_function(alone, default_timeout=60).run())


def choose(at, tmp_path, name):
    return at.selectbox(key="doc_file").set_value(tmp_path / name).run()


def test_turn_find_and_read(monkeypatch, tmp_path):
    at = page(monkeypatch, tmp_path, a__pdf=pdf([f"Sheet number {i}" + (" has rent" if i in (14, 20) else "") for i in range(1, 31)]))
    assert "Choose a document" in at.info[0].value
    clean(choose(at, tmp_path, "a.pdf"))
    assert at.text_area[0].value == "Sheet number 1" and at.button(key="btn_doc_previous").disabled
    clean(at.button(key="btn_doc_next").click().run())
    clean(at.button(key="btn_doc_later").click().run())
    assert at.text_area[0].value == "Sheet number 13"
    clean(at.text_input(key="doc_word").set_value("Rent").run())
    assert at.text_area[0].value == "Sheet number 14 has rent" and "**2** places on 2 of 30" in at.markdown[0].value
    clean(at.button(key="btn_doc_page_20").click().run())
    assert at.text_area[0].value == "Sheet number 20 has rent"
    clean(at.button(key="btn_doc_next").click().run())       # a page without the word can still be opened
    assert at.text_area[0].value == "Sheet number 21"
    clean(at.text_input(key="doc_word").set_value("nowhere").run())
    assert "was not found" in at.warning[0].value
    clean(at.toggle(key="doc_beside").set_value(False).run())
    assert not at.text_area


def test_locked_scanned_damaged_and_images(monkeypatch, tmp_path):
    at = page(monkeypatch, tmp_path, lock__pdf=pdf(["Secret"], password="abc"), scan__pdf=pdf([None, None]), bad__pdf=b"%PDF-1.4 no", pic__png=image())
    clean(choose(at, tmp_path, "lock.pdf"))
    assert "locked" in at.info[0].value
    assert "not the right" in at.text_input[0].set_value("no").run().error[0].value
    clean(at.text_input[0].set_value("abc").run())
    assert at.text_area[0].value == "Secret"
    clean(choose(at, tmp_path, "scan.pdf"))
    assert not at.text_area and any("OCR" in c.value for c in at.caption)
    assert "damaged" in choose(at, tmp_path, "bad.pdf").error[0].value
    clean(choose(at, tmp_path, "pic.png"))
    assert not at.number_input and not at.toggle


def test_the_text_goes_to_the_rest_of_the_app(monkeypatch, tmp_path):
    from src.ui import model_page
    got = {}
    monkeypatch.setattr(model_page, "save_model", lambda df, name: got.update(df=df, name=name) or "x.parquet")
    at = page(monkeypatch, tmp_path, a__pdf=pdf(["One two", "Three"]))
    clean(choose(at, tmp_path, "a.pdf"))
    clean(at.button(key="btn_doc_use").click().run())
    assert got["df"].Text.tolist() == ["One two", "Three"] and "Text analysis" in at.success[0].value
    assert at.session_state["select_dataset_sidebar"] == "x.parquet"
