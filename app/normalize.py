"""Arabic text normalization and light tokenization.

The same functions run at index time and at query time, so a spelling variant
in the question still finds the passage in the document.
"""

from __future__ import annotations

import re
import unicodedata

# Harakat, Quranic marks and superscript alef.
_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_TATWEEL = "\u0640"
_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u061c]")
_ALEF = re.compile(r"[\u0622\u0623\u0625\u0671]")  # آ أ إ ٱ -> ا
_YA = re.compile(r"[\u0626\u0649]")  # ئ ى -> ي
_TA_MARBUTA = "\u0629"  # ة -> ه
_AR_DIGITS = str.maketrans(
    "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
    "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9",
    "01234567890123456789",
)
_WORD = re.compile(r"[^\W_]+", re.UNICODE)

# Small Arabic + English stopword list. Normalized forms only (no hamza, no ta
# marbuta) because the list is compared after normalization.
_RAW_STOPWORDS = """
من في على الى عن ان انه انها انهم هذا هذه هذان هاتان ذلك تلك اولئك التي الذي الذين
اللاتي اللواتي لا لم لن ما ماذا كيف متى اين هل مع كان كانت كانوا يكون تكون يكونون
هو هي هم هن نحن انا انت انتم انتم قد لقد كل بعض او ثم حتى بين عند بعد قبل كما
لكن لكنه اي يا و ف ب ل ك ال عليه عليها فيه فيها منه منها به بها له لها هناك هنا
also the and for with that this from are was were will would can could should have
has had not but you your our their his her its it is be been being of to in on at
"""

STOPWORDS: set[str] = set()

_CLITIC_PREFIXES = ("و", "ف", "ب", "ل", "ك")


def normalize(text: str, *, unify_letters: bool = True) -> str:
    """Return the searchable copy of an Arabic string. The display text is kept
    separately, this copy is never shown to the user."""
    if not text:
        return ""
    out = unicodedata.normalize("NFKC", text)
    out = _ZERO_WIDTH.sub("", out)
    out = out.replace(_TATWEEL, "")
    out = _DIACRITICS.sub("", out)
    out = out.translate(_AR_DIGITS)
    if unify_letters:
        out = _ALEF.sub("\u0627", out)
        out = _YA.sub("\u064a", out)
        out = out.replace(_TA_MARBUTA, "\u0647")
    out = re.sub(r"[ \t\u00a0]+", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip().lower()


def strip_clitics(word: str) -> str:
    """Remove the common Arabic prefixes و ف ب ل ك and the article ال."""
    if len(word) > 3 and word[0] in _CLITIC_PREFIXES:
        word = word[1:]
    if len(word) > 3 and word.startswith("ال"):
        word = word[2:]
    return word


def tokenize(text: str) -> list[str]:
    """Words for BM25. Digits are kept as they are (clause numbers, codes)."""
    words = _WORD.findall(normalize(text))
    out: list[str] = []
    for word in words:
        if word.isdigit():
            out.append(word)
            continue
        word = strip_clitics(word)
        if len(word) < 2 or word in STOPWORDS:
            continue
        out.append(word)
    return out


def _init_stopwords() -> None:
    for word in _RAW_STOPWORDS.split():
        STOPWORDS.add(normalize(word))
        STOPWORDS.add(strip_clitics(normalize(word)))


_init_stopwords()


def looks_arabic(text: str) -> bool:
    """True when the text has more Arabic letters than Latin ones."""
    arabic = sum(1 for ch in text if "\u0600" <= ch <= "\u06ff")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    return arabic > latin


def detect_language(text: str) -> str:
    return "ar" if looks_arabic(text) else "en" if text.strip() else "ar"
