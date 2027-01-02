"""The chat with Claude or Gemini on the AI assistant page."""
import streamlit as st

from src import chat
from src.glossary import tip


def models() -> dict[str, str]:
    """{model id: text in the list}. All are shown, also without a key, so it can be seen that they exist."""
    return {m.id: f"{m.name} – {m.about}, on the internet" for m in chat.MODELS.values()}


def _typed() -> dict:
    return st.session_state.setdefault("chat_keys", {})


def _key(company: str) -> str | None:
    """The key for the company. Asks for it when there is none."""
    found = chat.available(_typed()).get(company)
    if found is None:
        st.info(f"{chat.MODELS[st.session_state.ai_model].name} needs a key from {company}. Put {' or '.join(chat.KEYS[company])} in the environment or in the file .env in the project folder, or type it here.")
        with st.form("chat_key_form", border=False):
            text = st.text_input(f"Key from {company}", type="password", key="chat_key", help=tip("chat_key"))
            if st.form_submit_button("Use the key", help=tip("btn_chat_key")) and text.strip():
                _typed()[company] = text.strip()
                st.rerun()
        return None
    key, where = found
    if company in _typed():
        a, b = st.columns([4, 1], vertical_alignment="center")
        a.caption(f"Key: {where}. It is not saved.")
        if b.button("Forget the key", key="chat_forget", help=tip("chat_forget")):
            del _typed()[company]
            st.rerun()
    else:
        st.caption(f"Key: {where}.")
    return key


def _sharing(company: str, has_data: bool) -> chat.Share:
    a, b = st.columns(2)
    values = a.toggle("Send values and results", key="chat_values", help=tip("chat_values"), disabled=not has_data) and has_data
    documents = b.toggle("Let it search documents", key="chat_documents", help=tip("chat_documents"))
    sent = ["your questions and the answers"]
    if has_data:
        sent.append("the column names, examples of values, and the first rows of each result" if values else "the names and types of the columns, and the queries")
    if documents:
        sent.append("the excerpts it finds in the documents")
    st.caption(f"**Sent to {company}:** {'; '.join(sent)}." + ("" if values or not has_data else " The values stay on this machine, unless you write them in a question."))
    return chat.Share(values, documents)


def controls(model: str, df) -> tuple[str | None, chat.Share]:
    company = chat.MODELS[model].company
    share = _sharing(company, df is not None)
    key = _key(company)
    if key:
        chat.warm(model, key)
    return key, share


def answer(df, name, question: str, model: str, key: str, share: chat.Share, search, log: list) -> dict:
    """Asks and shows the answer while it is written. Returns what is kept of it."""
    text = chat.system(df, share)
    talk = st.session_state.get("chat_talk")
    if talk is None or not talk.fits(model, text, share):
        # Answers that build on something that is not to be sent now do not go along, and never what a local model was asked
        before = [(t["question"], t["answer"] + chat.told(t["shown"])) for t in log if t.get("share") and not t.get("error")
                  and (share.values or not t["share"].values) and (share.documents or not t["share"].documents)]
        talk = chat.start(model, text, share, before)
    spent = chat.Spent()
    turn = {"question": question, "answer": "", "note": "", "share": share}
    place, tables, written = st.empty(), st.container(), ""

    def at_once(sql, table):
        tables.dataframe(table, hide_index=True, width="stretch")
        spent.seen()

    worker = chat.Worker(df, share, search, on_table=at_once)
    place.caption("Thinking...")
    try:
        for piece in chat.ask(talk, question, key, worker, spent):
            written += piece
            place.markdown(chat.safe(written))
        st.session_state.chat_talk = talk
    except chat.ChatError as e:
        turn["error"] = str(e)
    turn["answer"], turn["shown"] = written, worker.shown
    m = chat.MODELS[model]
    if spent.first is not None:
        turn["note"] = (f"{m.name}. First result after {spent.first:.1f} s, finished after {spent.total:.1f} s, {chat.money(spent.dollars(m))}."
                        + (f" The numbers in the table are calculated by DuckDB on {len(df):,} rows in {name}. Read the query to see how the question was understood." if any(k == "table" for k, *_ in worker.shown) else ""))
    return turn


def clear() -> None:
    st.session_state.pop("chat_talk", None)
