"""Which Tesseract models a book is read with: by script and language, and what each can write."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

from cassiodorus.shared.core.repository_paths import MODELS_FOLDER as REPO_MODELS, SYSTEM_TESSDATA_FOLDER
from cassiodorus.shared.model import Decisions


# BCP 47 language -> Tesseract language model
LANGUAGE_MODELS = {"en": "eng", "fr": "fra", "de": "deu", "it": "ita", "es": "spa", "pt": "por", "ca": "cat",
                   "pl": "pol", "cs": "ces", "sv": "swe", "da": "dan", "nl": "nld", "hu": "hun", "la": "lat",
                   "ro": "ron", "vi": "vie", "el": "ell", "ru": "rus", "uk": "ukr", "he": "heb"}
# Script -> model. Only the Latin and Fraktur script models are installed; the others use a language model.
SCRIPT_MODELS = {"Latn": "Latin", "Latf": "Fraktur", "Grek": "ell", "Cyrl": "rus", "Hebr": "heb"}
# How the book's model is built from its script and languages:
#   script: the script model only;  lang: the language models;  lang+script: both (slower, wider charset)
MODEL_MODES = ("script", "lang", "lang+script")


ALPHABETS_DIR = REPO_MODELS / "alphabets"
MIN_MISSING_LETTER_SHARE = 0.001  # a letter the book uses this often (of all letters read)...
MIN_MISSING_LETTER_COUNT = 3  # ...and at least this many times...
MIN_MISSING_LETTER_WORDS = 2  # ...in this many different words must be in every model the book is read with


def get_book_script(decisions: Decisions | None) -> str:
    return decisions.script if decisions else "Latn"


def choose_book_model(script: str, languages: tuple[str, ...], mode: str, fraktur: str = "Fraktur",
                      latin: str = "Latin", has_frk: bool = True) -> str:
    """Tesseract -l value for a book. Fraktur books keep the Fraktur script model (plus frk for German):
    the language models for German, Danish etc. are trained on Antiqua. fraktur and latin name the script
    models to use (e.g. our fine-tuned ones), and mode one of MODEL_MODES, all as pick_model specs
    ("vi:script,*:lang+script": a language whose own script model is trained needs no language model)."""
    mode = pick_model(mode, languages) or "lang+script"
    if script == "Latf":
        # frk (German Fraktur) alongside the script model: 1.7% vs 3.0% adjusted CER on dev German Fraktur
        return pick_model(fraktur, languages) + ("+frk" if has_frk and "de" in languages else "")
    script_model = pick_model(latin, languages) if script == "Latn" else SCRIPT_MODELS.get(script, "Latin")
    language_models = [LANGUAGE_MODELS[lang] for lang in languages if lang in LANGUAGE_MODELS]
    if mode == "script" or not language_models:
        return script_model
    if mode == "lang":
        return "+".join(language_models)
    return "+".join(language_models + [script_model])


def pick_model(spec: str, languages: tuple[str, ...]) -> str:
    """A script model from a spec: "Model", or per language "de:Latin_ce,*:Latin" (first listed language
    of the book that has an entry; * for the rest)."""
    if ":" not in spec:
        return spec
    table = dict(item.split(":", 1) for item in spec.split(","))
    return next((table[lang] for lang in languages if lang in table), table.get("*", ""))


def drop_incomplete_models(model: str, script_text: str, tessdata: str = "") -> tuple[str, list[str]]:
    """Drop from a combined -l value each language model that lacks letters the script model reads often
    in the book (Tesseract's lat has no æ, œ or ú, which liturgical Latin is full of; read with it, æ
    comes out as "se"). Returns the -l value and a note per model dropped."""
    model_names = model.split("+")
    if len(model_names) < 2:
        return model, []
    kept_names, notes = [], []
    for model_name in model_names:
        if model_name in LANGUAGE_MODELS.values():
            alphabet = read_model_alphabet(model_name, tessdata)
            lacking_letters = find_missing_letters(script_text, alphabet) if alphabet else []
            if lacking_letters:
                notes.append(f"language model {model_name} dropped: it cannot write {' '.join(lacking_letters)}, "
                             "which the book uses")
                continue
        kept_names.append(model_name)
    return "+".join(kept_names), notes


def read_model_alphabet(name: str, tessdata: str = "") -> frozenset[str]:
    """The characters a Tesseract model can write (its LSTM unicharset); empty if the model is not found.
    Kept in models/alphabets/, keyed by the model file's size and time."""
    model_path = (Path(tessdata) if tessdata else SYSTEM_TESSDATA_FOLDER) / f"{name}.traineddata"
    if not model_path.exists():
        return frozenset()
    resolved_path = model_path.resolve()
    stat = resolved_path.stat()
    cache_key = hashlib.sha256(f"{resolved_path}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:12]
    cache_path = ALPHABETS_DIR / f"{name}-{cache_key}.txt"
    if not cache_path.exists():
        with tempfile.TemporaryDirectory() as temp_dir:
            prefix = Path(temp_dir) / f"{name}."
            subprocess.run(["combine_tessdata", "-u", str(resolved_path), str(prefix)], capture_output=True, check=True)
            lines = Path(f"{prefix}lstm-unicharset").read_text(encoding="utf-8").splitlines()[1:]
        ALPHABETS_DIR.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("\n".join(ln.split(" ", 1)[0] for ln in lines if ln.strip()), encoding="utf-8")
    return frozenset(cache_path.read_text(encoding="utf-8").splitlines())


def find_missing_letters(text: str, alphabet: frozenset[str]) -> list[str]:
    """Letters `text` uses often (MIN_MISSING_LETTER_SHARE, MIN_MISSING_LETTER_COUNT) inside words, that
    `alphabet` lacks. Only letters in words of two letters or more, and in MIN_MISSING_LETTER_WORDS different
    words, count: a symbol or ornament read as a letter stands alone (Marinetti: "Ø" four times)."""
    words = [w for w in (t.strip(".,;:!?()[]«»\"'’-") for t in unicodedata.normalize("NFC", text).split())
             if sum(ch.isalpha() for ch in w) >= 2]
    letter_counts = Counter(ch for w in words for ch in w if ch.isalpha())
    word_counts = Counter(ch for w in set(words) for ch in set(w) if ch.isalpha())
    total = sum(letter_counts.values())
    return sorted(ch for ch, n in letter_counts.items()
                  if n >= MIN_MISSING_LETTER_COUNT and n >= MIN_MISSING_LETTER_SHARE * total
                  and word_counts[ch] >= MIN_MISSING_LETTER_WORDS and ch not in alphabet)


def get_models_by_script(decisions: Decisions | None) -> dict[str, str]:
    """Script -> Tesseract model for this book: the probe's choice for the book's script, defaults for the rest."""
    return {**SCRIPT_MODELS, **(decisions.models if decisions else {})}
