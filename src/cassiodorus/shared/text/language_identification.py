"""Language identification from recognized text, with our own short lists of common function words.

A page of correctly read text in language L has a high share of L's function words; text read with the
wrong model (Fraktur letters through an Antiqua model, say) has almost none in any language. The same
measure therefore picks both the language and the better-reading model.
Lists are lower case, in the spelling of 1850-1930 where it differs (Danish "paa", German "daß").
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

FUNCTION_WORDS: dict[str, frozenset[str]] = {lang: frozenset(words.split()) for lang, words in {
    "en": "the of and to a in that is was he for it with as his on be at by i had not are but from which this",
    "fr": "de la le et les des en un du une que est pour qui dans par pas au sur il ne se plus ce avec son sa",
    "de": "der die und in den von zu das mit sich des auf für ist im dem nicht ein eine als auch es an er so daß "
          "dass wie aus",
    "it": "di e il la che a in per un del non è le si da con una della al gli ma come nel lo dei",
    "es": "de la que el en y a los se del las un por con no una su para es al lo como más pero sus",
    "pt": "de a o que e do da em um para é com não uma os no se na por mais as dos como mas ao",
    "ca": "de la i el que a en les els per del un es una amb no dels al lo y com més si seu ab pera aquell "
          "aquella als són és sa hi ne fins tot cuan axò ell",
    "pl": "i w się nie na z że do to jest a o jak co ale po od tak za go jego przez jej ich był",
    "cs": "a se v na je že to s z do o jako ale k i by jsem byl jeho tak pro který ve si aby",
    "sv": "och att det som en på är av för med till den har de inte om ett han men var jag så sig från hvad",
    "da": "og at i det en den til er som paa på med for af der ikke han de var sig har et men om fra ham",
    "nl": "de en van het een in is dat op te zijn die met voor niet aan er als hij maar om ook door zich bij",
    "hu": "a az és hogy nem is egy meg ez csak de már volt mint van el még ki azt mert ha sem minden pedig vagy",
    "la": "et in est non ad cum quod qui ut sed de quae si esse per ex a ab sunt nec atque enim autem etiam hoc",
    "ro": "și în de la cu a pe nu să din se că o un care mai este ce pentru lui sau au fost cel dar",
    "vi": "và của là có không người những một các cho trong đã với được này ta thì mà nói rằng đi lại ra nhà con",
    "el": "και το της του να τα την η ο με που απο σε ειναι των τον για οι δε θα τη τους εις ως",
    "ru": "и в не на что я с он как а по это к но его из у то же за было",
    "uk": "і в не на що з й та до як у він а його це по за від так але",
    "he": "של את על לא הוא כי אשר עם זה גם אל כל היה או אם בין לו מן",
}.items()}

_TOKEN_PATTERN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?", re.UNICODE)
_OLD_LETTER_FORMS = str.maketrans({"ſ": "s", "ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț"})


_LANGUAGES_PER_WORD = Counter(w for fw in FUNCTION_WORDS.values() for w in fw)  # how many languages list each word


_LANGUAGE_FAMILIES = ({"es", "ca", "pt", "it", "fr", "la"}, {"da", "sv"}, {"ru", "uk"}, {"cs", "pl"}, {"de", "nl"})


MIN_SECOND_LANGUAGE_SHARE = 0.6  # a second language counts when its rate is at least this share of the first's
MIN_FUNCTION_WORD_RATE = 0.05  # below this the text is not read as any listed language...
# ...unless MIN_DISTINCT_LETTER_SHARE of its letters are ones only that language uses
DISTINCT_LETTERS = {"vi": frozenset("ơưđạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ")}
MIN_DISTINCT_LETTER_SHARE = 0.03


@dataclass(frozen=True)
class LanguageGuess:
    languages: tuple[str, ...]  # most likely first; a second one when the text clearly mixes two
    rate: float  # function-word share of the first language: how much the text reads as real language
    words: int


def identify_language(text: str) -> LanguageGuess:
    rates = measure_function_word_rates(text)
    ranked = sorted(rates.items(), key=lambda kv: kv[1], reverse=True)
    top_language, top_rate = ranked[0]
    word_count = len(split_into_tokens(text))
    if top_rate < MIN_FUNCTION_WORD_RATE:
        # verse and lists have few function words; some languages show in their letters anyway
        by_letters = _identify_by_letters(text)
        return LanguageGuess((by_letters,) if by_letters else (), top_rate, word_count)
    second_languages = [lang for lang, r in ranked[1:2] if r >= MIN_SECOND_LANGUAGE_SHARE * top_rate
                        and not _is_related(lang, top_language)]
    return LanguageGuess((top_language, *second_languages), top_rate, word_count)


def measure_function_word_rates(text: str) -> dict[str, float]:
    """Language -> share of the text's words that are its function words, each weighted 1/(languages listing it).

    The weighting keeps words common to many languages ("de", "a", "in") from deciding between relatives.
    """
    words = split_into_tokens(text)
    if not words:
        return {lang: 0.0 for lang in FUNCTION_WORDS}
    counts = Counter(words)
    return {lang: sum(n / _LANGUAGES_PER_WORD[w] for w, n in counts.items() if w in fw) / len(words)
            for lang, fw in FUNCTION_WORDS.items()}


def split_into_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).translate(_OLD_LETTER_FORMS)
    return [_strip_greek_accents(t.lower()) for t in _TOKEN_PATTERN.findall(text)]


def _identify_by_letters(text: str) -> str | None:
    """A language that letters found nowhere else give away (DISTINCT_LETTERS), or None."""
    letters = [c for c in text.lower() if c.isalpha()]
    for language, distinct in DISTINCT_LETTERS.items():
        if letters and sum(c in distinct for c in letters) >= MIN_DISTINCT_LETTER_SHARE * len(letters):
            return language
    return None


def _strip_greek_accents(word: str) -> str:
    """Polytonic and monotonic Greek compared without accents and breathings."""
    if not any("\u0370" <= c <= "\u03ff" or "\u1f00" <= c <= "\u1fff" for c in word):
        return word
    stripped = "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))
    return unicodedata.normalize("NFC", stripped)


def _is_related(a: str, b: str) -> bool:
    """Close relatives share many function words; one of them scoring high does not mean the text mixes them."""
    return any(a in f and b in f for f in _LANGUAGE_FAMILIES)
