"""Documents: PDF pages and images as pictures, with the text beside them."""
import hashlib
from pathlib import Path

import streamlit as st

from src import assistant as ai
from src import docview as dv
from src.glossary import tip
from src.ui import model_page
from src.ui.cache import cache_data

ACROSS, AT_ONCE = 6, 12               # small pages in a row, and in all


@cache_data(show_spinner="Reading the document …", max_entries=6)
def _about(key: str, _data: bytes, _password: str) -> dict:
    return dv.about(_data, _password)


@cache_data(show_spinner="Drawing the page …", max_entries=60)
def _picture(key: str, _data: bytes, page: int, wide: int, word: str, _password: str) -> bytes:
    return dv.picture(_data, page, wide, word, _password)


@cache_data(show_spinner="Searching …", max_entries=20)
def _hits(key: str, _data: bytes, word: str, _password: str) -> dict:
    return dv.hits(_data, word, _password)


def _choose() -> tuple | None:
    """(name, content)."""
    found = dv.on_this_machine("data", ai.FOLDER)
    a, b = st.columns([3, 2])
    chosen = a.selectbox("Document", found, index=None, format_func=lambda p: p.name, placeholder="Choose a document" if found else "No documents in the data folder", key="doc_file", help=tip("doc_file"))
    sent = b.file_uploader("Or upload one", type=list(dv.TYPES), key="doc_upload", help=tip("doc_upload"))
    if sent is not None:
        return sent.name, sent.getvalue()
    return (chosen.name, Path(chosen).read_bytes()) if chosen else None


def _go(key: str, page: int) -> None:
    st.session_state[key] = page


def _use(name: str, text: list) -> None:
    try:
        st.session_state["select_dataset_sidebar"] = model_page.save_model(dv.as_table(name, text), f"{Path(name).stem}_text")
        st.session_state["doc_said"] = True
    except Exception as e:             # the page must say why, also when the disk is full
        st.session_state["doc_said"] = str(e)


def _small(key: str, data: bytes, password: str, pages: list, now: int, at: str, found: dict) -> None:
    """Small pages to click on."""
    first = pages.index(now) // AT_ONCE * AT_ONCE if now in pages else 0
    shown = pages[first:first + AT_ONCE]
    with st.expander(f"All pages ({len(pages)})" if not found else f"Pages with the word ({len(pages)})", expanded=True, icon=":material/grid_view:"):
        for start in range(0, len(shown), ACROSS):
            for box, p in zip(st.columns(ACROSS), shown[start:start + ACROSS]):
                box.image(_picture(key, data, p, dv.THUMB, "", password), width="stretch", alt=f"Small picture of page {p}")
                box.button(f"Page {p}" + (f" · {found[p]}" if found else ""), key=f"btn_doc_page_{p}", type="primary" if p == now else "secondary", width="stretch", on_click=_go, args=(at, p), help=tip("btn_doc_page"))
        if len(pages) > AT_ONCE:
            a, b, c = st.columns([1, 3, 1], vertical_alignment="center")
            a.button("Earlier", icon=":material/chevron_left:", key="btn_doc_earlier", disabled=first == 0, on_click=_go, args=(at, pages[max(first - AT_ONCE, 0)]), help=tip("btn_doc_more"))
            b.caption(f"{first + 1}–{first + len(shown)} of {len(pages)}")
            c.button("Later", icon=":material/chevron_right:", key="btn_doc_later", disabled=first + AT_ONCE >= len(pages), on_click=_go, args=(at, pages[min(first + AT_ONCE, len(pages) - 1)]), help=tip("btn_doc_more"))


def render() -> None:
    st.caption("PDF, PNG, JPG, TIFF, WebP, BMP and GIF. The file is only read, and nothing is sent out.")
    said = st.session_state.pop("doc_said", None)
    if said is True:
        st.success("The text is selected in the menu on the left, with one row per page. Open **Text analysis** to work with it." + (" Remove the uploaded file in the menu first." if st.session_state.get("uploader_sidebar") else ""))
    elif said:
        st.error(f"The text could not be saved: {said}")
    chosen = _choose()
    if not chosen:
        st.info("Choose a document or upload one, and its pages are shown here.")
        return
    name, data = chosen
    key, password = hashlib.sha256(data).hexdigest(), ""
    try:
        try:
            facts = _about(key, data, password)
        except dv.Locked:
            password = st.text_input("Password", type="password", key=f"doc_password_{key[:12]}", help=tip("doc_password"))
            if not password:
                st.info("This PDF is locked. Type its password to see it.")
                return
            # The password is part of the key, so that a wrong one never opens what a right one has opened
            key += hashlib.sha256(password.encode()).hexdigest()
            try:
                facts = _about(key, data, password)
            except dv.Locked:
                st.error("That is not the right password.")
                return
        _document(name, data, key, password, facts)
    except ValueError as e:
        st.error(f"{name}: {e}")


def _document(name: str, data: bytes, key: str, password: str, facts: dict) -> None:
    n, text = facts["pages"], facts["text"]
    words, empty = sum(len(t.split()) for t in text), [i for i, t in enumerate(text, 1) if not t]
    at = f"doc_page_{key[:12]}"
    st.session_state.setdefault(at, 1)
    word = ""
    if words:
        word = st.text_input("Find in the document", key="doc_word", placeholder="A word or a phrase", help=tip("doc_word")).strip()
    found = _hits(key, data, word, password) if word else {}
    if word:
        if found:
            st.markdown(f"**{sum(found.values()):,}** {'place' if sum(found.values()) == 1 else 'places'} on {len(found)} of {n} pages")
            if st.session_state.get("doc_word_last") != (key, word) and st.session_state[at] not in found:
                st.session_state[at] = next(iter(found))      # a new search opens the first page that has it
        else:
            st.warning(f"“{word}” was not found." + (f" {len(empty)} of {n} pages have no text to search in." if empty else ""))
    st.session_state["doc_word_last"] = (key, word)
    if n > 1:
        _small(key, data, password, list(found) or list(range(1, n + 1)), st.session_state[at], at, found)
        a, b, c = st.columns([1, 2, 1], vertical_alignment="bottom")
        page = int(b.number_input(f"Page, of {n}", 1, n, key=at, help=tip("doc_page")))
        a.button("Previous", icon=":material/arrow_back:", key="btn_doc_previous", disabled=page == 1, width="stretch", on_click=_go, args=(at, page - 1), help=tip("btn_doc_turn"))
        c.button("Next", icon=":material/arrow_forward:", key="btn_doc_next", disabled=page == n, width="stretch", on_click=_go, args=(at, page + 1), help=tip("btn_doc_turn"))
    else:
        page = 1
    beside = bool(words) and st.toggle("Show the text beside the page", value=True, key="doc_beside", help=tip("doc_beside"))
    left, right = st.columns([3, 2]) if beside else (st.container(), None)
    shown = _picture(key, data, page, dv.WIDE, word, password)
    w, h = facts["sizes"][page - 1]
    left.image(shown, width="stretch" if facts["unit"] == "mm" else "content", alt=f"Page {page} of {name}", caption=f"{facts['kind']} · {w:,} × {h:,} {facts['unit']}")
    if right is not None:
        if text[page - 1]:
            right.text_area(f"Text on page {page}", text[page - 1], height=620, key=f"doc_text_{key[:12]}_{page}", help=tip("doc_text"))
        else:
            right.info("This page has no text, only a picture. It may be scanned.")
    if empty and facts["kind"] == "PDF":
        st.caption(("No page has" if len(empty) == n else f"{len(empty)} of {n} pages do not have") + " text that can be copied or searched. Scanned pages need text recognition (OCR) first, and the app does not do that.")
    a, b, c = st.columns(3)
    a.download_button("Download this page as PNG", shown, f"{Path(name).stem}_page_{page}.png", "image/png", key="btn_doc_png", on_click="ignore", width="stretch", help=tip("btn_doc_png"))
    if words:
        b.download_button("Download the text", "\n\n".join(text).encode("utf-8"), f"{Path(name).stem}.txt", "text/plain", key="btn_doc_txt", on_click="ignore", width="stretch", help=tip("btn_doc_txt"))
        c.button("Use the text in the whole app", key="btn_doc_use", width="stretch", on_click=_use, args=(name, text), help=tip("btn_doc_use"))
