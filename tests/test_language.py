"""The app speaks English. Norwegian is only kept where it is matched against data or questions."""
import ast
import glob
import re

from src import assistant as ai
from src.glossary import TERMS, find

# Common Norwegian words that are not also English words
WORDS = re.compile(r"[æøå«»]|\b(og|ikke|eller|som|til|av|på|er|ingen|velg|antall|rader|raden|kolonnen?|kolonner|snitt|fra|hver|hvor|hva|feil|bare|alle|mot|uten|mellom|"
                   r"siste|første|forrige|skal|ulike?|noen|hele|lagre|kjør|vis|modellen|modeller|verdier?|beløp|avvik|budsjett|regnskap|prognose|kunder|kjøp|trener|"
                   r"tegner|mangler|finnes|endring|merforbruk|mindreforbruk|nedgang|gjennomsnitt|utvalg|usikkerhet)\b", re.I)
# Patterns that recognise Norwegian column names, values and questions, and the search aliases
MATCHERS = ("src/infer.py", "src/finmodel_read.py", "src/geo.py", "src/glossary.py", "src/create_test_data.py")
ALLOWED = ("|", "\\w*", "[a-z", "hva hvordan", "merforbruk, mindreforbruk", '"). largest merforbruk', "hittil i år", "a-zæøå", "[a-zæøå]", "a-zæøå]+", "a-zæøå]{3}")


def _shown(file):
    tree = ast.parse(open(file, encoding="utf-8").read())
    docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr)}
    return [(n.lineno, n.value) for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


def test_no_norwegian_on_screen():
    left = [f"{f}:{line} {text[:80]!r}" for f in ["app.py", *(p.replace("\\", "/") for p in glob.glob("src/**/*.py", recursive=True))] if f not in MATCHERS
            for line, text in _shown(f) if WORDS.search(text) and not any(a in text.casefold() for a in ALLOWED)]
    assert not left


def test_explanations_are_english():
    assert not [t for t, (text, _) in TERMS.items() if WORDS.search(f"{t} {text}")]


def test_questions_are_understood_in_both_languages():
    import pandas as pd
    df = pd.DataFrame({"a": [1, 2]})
    for english, norwegian, term in (("What is overfitting?", "Hva er overtilpasning?", "Overfitting"), ("Explain a confusion matrix", "Forklar forvirringsmatrise", "Confusion matrix"),
                                     ("what is a p-value", "hva er p-verdi", "p-value")):
        assert term in find(english) and term in find(norwegian)
    assert ai.is_about_data("How many rows are there in the dataset?", df) and ai.is_about_data("Hvor mange rader er det?", df)
    # Everyday words are not mistaken for terms
    assert not {"Mean", "Mode", "Range", "Support"} & set(find("What does this model mean, and do you support a range of files?"))


def test_the_assistant_is_told_to_answer_in_english_last():
    import pandas as pd
    from src.assistant import knowledge_prompt
    found = pd.DataFrame({"document": ["a.pdf"], "page": [1], "text": ["Recall."]})
    assert "in English" in knowledge_prompt("Når bør jeg bruke recall?", found).splitlines()[-1]
