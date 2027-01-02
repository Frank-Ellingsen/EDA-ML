"""Kaggle on the internet: find competitions and datasets, download them, submit and read the scores. Nothing is sent before one of these is called."""
import contextlib
import io
import os
import re
import shutil
import tempfile
import threading
import zipfile
from pathlib import Path

import pandas as pd

from src import keys

NAMES = ("KAGGLE_API_TOKEN", "KAGGLE_API_KEY")
COMPETITION, DATASET = "Competitions", "Datasets"
TABLES = (".csv", ".xlsx", ".xlsm", ".parquet")
LARGEST = 2e9          # bytes. Larger downloads are picture and video competitions, which the app cannot use
SITE = "https://www.kaggle.com"
_lock = threading.Lock()
_kept: dict = {}       # token -> the client


class KaggleError(Exception):
    """Something the user can read and act on."""


def _saved() -> str | None:
    """Where Kaggle's own program has saved a sign-in."""
    home = Path(os.environ.get("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle")
    return next((f"{home.name}/{n} in your user folder" for n in ("access_token", "kaggle.json", "credentials.json") if (home / n).is_file()), None)


def found() -> str | None:
    """Where the key is, or None. The key itself is never returned to the page."""
    return keys.find(*NAMES)[1] or _saved()


def _client():
    """Kaggle's own client, signed in once for each key."""
    token = keys.get(*NAMES) or ""
    with _lock:
        if token not in _kept:
            before = {n: os.environ.get(n) for n in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME")}
            if token.upper().startswith("KGAT_"):
                os.environ["KAGGLE_API_TOKEN"] = token
            elif token:                 # the older kind, which goes with a user name
                user = keys.get("KAGGLE_USERNAME")
                if not user:
                    raise KaggleError("This is an older Kaggle key, which also needs KAGGLE_USERNAME. Add it, or make a new token under Settings on kaggle.com.")
                os.environ.pop("KAGGLE_API_TOKEN", None)
                os.environ |= {"KAGGLE_KEY": token, "KAGGLE_USERNAME": user}
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    from kaggle.api.kaggle_api_extended import KaggleApi
                    api = KaggleApi()
                    api.authenticate()
            except SystemExit:
                raise KaggleError("Kaggle did not accept the key. Make a new token under Settings on kaggle.com.") from None
            except Exception as e:
                raise _readable(e) from None
            finally:
                for n, v in before.items():
                    os.environ.pop(n, None) if v is None else os.environ.__setitem__(n, v)
            _kept.clear()
            _kept[token] = api
        return _kept[token]


def _readable(e: Exception, ref: str = "") -> KaggleError:
    if isinstance(e, KaggleError):
        return e
    code = getattr(getattr(e, "response", None), "status_code", None)
    if code == 401:
        return KaggleError("Kaggle did not accept the key. Make a new token under Settings on kaggle.com.")
    if code == 403:
        return KaggleError(f"Kaggle does not give access. For a competition you first have to join and accept the rules: {SITE}/competitions/{ref}/rules" if ref and "/" not in ref
                           else "Kaggle does not give access to this.")
    if code == 404:
        return KaggleError("Kaggle did not find this. Check the name.")
    if code == 429:
        return KaggleError("Too many requests to Kaggle in a short time. Wait a little and try again.")
    if code:
        return KaggleError(f"Kaggle could not do this ({code}).")
    if isinstance(e, OSError):          # requests' own network errors are OSErrors too
        return KaggleError("No contact with Kaggle. Check the internet connection.")
    return KaggleError(f"Kaggle could not do this: {str(e)[:200]}")


def _call(what, *args, ref: str = "", **more):
    """One call to Kaggle, without what its client prints, and with errors that can be read."""
    api = _client()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return getattr(api, what)(*args, **more)
    except (Exception, SystemExit) as e:
        raise _readable(e if isinstance(e, Exception) else Exception("stopped"), ref) from None


def name_of(text: str) -> str:
    """A competition or dataset from what was typed: its name or its address."""
    text = text.strip().split("?")[0].rstrip("/")
    if m := re.search(r"kaggle\.com/(?:competitions|c)/([\w-]+)", text):
        return m[1]
    if m := re.search(r"kaggle\.com/datasets/([\w-]+/[\w.-]+)", text):
        return m[1]
    return text


def search(kind: str, text: str, ended: bool = False) -> pd.DataFrame:
    """Ref is the name to use in the other functions."""
    if kind == DATASET:
        got = _call("dataset_list", search=text or None, file_type="csv") or []
        rows = [(d.title, d.ref, (d.total_bytes or 0) / 1e6, d.vote_count, d.license_name or "", _day(d.last_updated), f"{SITE}/datasets/{d.ref}") for d in got if d]
        return pd.DataFrame(rows, columns=["Title", "Ref", "MB", "Votes", "License", "Updated", "Page"])
    got = _call("competitions_list", search=text or None, category="all" if ended else None)
    rows = [(c.title, name_of(str(c.ref)), c.evaluation_metric or "", c.team_count, _day(c.deadline), bool(c.user_has_entered), bool(c.is_kernels_submissions_only), f"{SITE}/competitions/{name_of(str(c.ref))}")
            for c in (got.competitions if got else []) if c]
    return pd.DataFrame(rows, columns=["Title", "Ref", "Metric", "Teams", "Deadline", "Joined", "Notebook only", "Page"])


def _day(when):
    return None if when is None else pd.Timestamp(when).tz_localize(None) if pd.Timestamp(when).tz else pd.Timestamp(when)


def files(kind: str, ref: str) -> pd.DataFrame:
    """Name and size of each file."""
    got = _call("dataset_list_files" if kind == DATASET else "competition_list_files", ref, page_size=200, ref=ref)
    rows = [(str(f.name), (f.total_bytes or 0) / 1e6) for f in (got.files or []) if f]
    more = bool(getattr(got, "next_page_token", ""))
    t = pd.DataFrame(rows, columns=["File", "MB"])
    t.attrs["more"] = more
    return t


def folder(root: str | Path, ref: str) -> Path:
    clean = re.sub(r"[^\w.-]+", "_", ref).strip("._")
    if not clean:
        raise KaggleError("Choose a competition or a dataset.")
    return Path(root) / "kaggle" / clean


def tables(where: Path) -> list[Path]:
    """The files the app can read, largest first."""
    return sorted((p for p in where.rglob("*") if p.suffix.casefold() in TABLES and p.is_file()), key=lambda p: -p.stat().st_size) if where.is_dir() else []


def download(kind: str, ref: str, root: str | Path) -> list[Path]:
    """Fetches and unpacks all files. Returns the tables. What was downloaded before is only replaced when everything has arrived."""
    listed = files(kind, ref)
    size = listed.MB.sum() * 1e6
    if listed.attrs["more"] or size > LARGEST:
        raise KaggleError(f"This is {size / 1e9:.1f} GB or more, in many files. Download the tables you need from the page on kaggle.com instead.")
    goal = folder(root, ref)
    goal.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(goal.parent).free < 3 * size + 5e8:
        raise KaggleError(f"Too little room on the disk for {size / 1e6:,.0f} MB. Make room and try again.")
    with tempfile.TemporaryDirectory(dir=goal.parent, prefix="_fetch_") as tmp:
        _call("dataset_download_files" if kind == DATASET else "competition_download_files", ref, path=tmp, force=True, quiet=True, unzip=True, ref=ref)
        for inner in list(Path(tmp).rglob("*.zip")):          # older competitions have each table in a zip of its own
            with zipfile.ZipFile(inner) as z:
                for m in z.namelist():
                    if Path(m).suffix.casefold() in TABLES and not m.startswith("__MACOSX"):
                        z.extract(m, inner.parent)
        got = tables(Path(tmp))
        if not got:
            raise KaggleError("There are no tables (CSV, Excel or Parquet) in this download.")
        for p in got:
            to = goal / p.relative_to(tmp)
            to.parent.mkdir(parents=True, exist_ok=True)
            os.replace(p, to)
    return tables(goal)


def submit(ref: str, content: bytes, message: str) -> str:
    """Uploads a submission, which counts against the daily limit. Returns Kaggle's answer."""
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "submission.csv"
        f.write_bytes(content)
        got = _call("competition_submit", str(f), message[:500], ref, quiet=True, ref=ref)
    text = str(getattr(got, "message", "") or "")
    if "success" not in text.casefold():
        raise KaggleError(f"Kaggle did not take the submission: {text or 'no answer'}")
    return text


def scores(ref: str) -> pd.DataFrame:
    """Your submissions, newest first."""
    got = _call("competition_submissions", ref, ref=ref) or []
    state = lambda s: str(getattr(s, "name", s)).rsplit(".", 1)[-1].replace("SUBMISSION_STATUS_", "").capitalize()
    return pd.DataFrame([(_day(s.date), s.description or "", state(s.status), pd.to_numeric(s.public_score or None, errors="coerce"), pd.to_numeric(s.private_score or None, errors="coerce"), s.error_description or "")
                         for s in got if s], columns=["Sent", "What was sent", "Status", "Public score", "Final score", "Error"])


def standing(ref: str) -> tuple[int | None, int | None]:
    """(your rank, number of teams), when Kaggle gives them."""
    got = _call("competitions_list", search=ref, category="all")
    c = next((c for c in (got.competitions if got else []) if c and name_of(str(c.ref)) == ref), None)
    return (c.user_rank or None, c.team_count or None) if c else (None, None)
