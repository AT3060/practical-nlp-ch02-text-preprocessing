"""
cleaning.py - "Text Extraction and Cleanup" (book, Chapter 2).

Raw text from the real world is messy. Before any linguistic processing, we
remove everything that is not the actual text and bring characters into one
consistent form. The functions below each do ONE such job, so that they can
be tested separately and combined freely (see pipeline.py).

    strip_html          HTML tags and entities  ->  plain text     (BeautifulSoup)
    normalize_unicode   different encodings of the same character -> one form
    remove_accents      "café" -> "cafe"  (careful: destroys German umlauts!)
    replace_urls        "see http://..."  ->  "see "
    replace_emails      "mail me at a@b.de" -> "mail me at "
    normalize_whitespace  many spaces / line breaks -> one space
    correct_spelling    "awsome" -> "awesome"   (slow; for small texts)
    detect_language     "Ein guter Film" -> "de"
    clean_text          the usual combination of the steps above
"""

import re
import unicodedata
import warnings

# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
def strip_html(text: str) -> str:
    """
    Remove HTML markup and decode HTML entities, using BeautifulSoup (as in the book).

    >>> strip_html("Great film!<br /><br />Loved it &amp; the music.")
    'Great film! Loved it & the music.'

    Why BeautifulSoup and not a regular expression like r"<[^>]+>"?
    * it decodes entities: "&amp;" -> "&", "&quot;" -> '"'
    * it understands real HTML structure instead of guessing with a pattern
    get_text(" ") puts a space where a tag was, so words separated only by a
    tag ("end<br />Start") don't get glued together ("endStart").
    """
    from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

    # Quick exit: text without "<" or "&" contains no HTML at all.
    if "<" not in text and "&" not in text:
        return text
    with warnings.catch_warnings():
        # BeautifulSoup warns when a text looks like a file name or URL; for
        # short review snippets this warning is just noise.
        warnings.simplefilter("ignore", MarkupResemblesLocatorWarning)
        return BeautifulSoup(text, "html.parser").get_text(" ")


def strip_html_regex(text: str) -> str:
    """
    The "quick and dirty" alternative: delete everything between < and >.
    Kept here only to COMPARE with strip_html() in notebook 01. It leaves
    entities like "&amp;" untouched and removes text such as "a <3 b > c".
    """
    return re.sub(r"<[^>]+>", " ", text)


# ---------------------------------------------------------------------------
# Unicode
# ---------------------------------------------------------------------------
def normalize_unicode(text: str, form: str = "NFKC") -> str:
    """
    Bring every character into one canonical Unicode form.

    The same visible character can be stored in different ways, e.g. "é" is
    either ONE code point (U+00E9) or TWO ("e" + combining accent U+0301).
    Compatibility forms also map look-alikes to plain characters:
    "ﬁ" (ligature) -> "fi", "①" -> "1", full-width "Ａ" -> "A", non-breaking
    space -> normal space.

    form: "NFC", "NFD", "NFKC" or "NFKD". NFKC is the usual choice for text
    analysis: composed characters + compatibility mapping.
    """
    return unicodedata.normalize(form, text)


def replace_typographic_quotes(text: str) -> str:
    """Replace curly quotes and long dashes with their plain ASCII versions."""
    table = str.maketrans({
        "‘": "'", "’": "'",     # ‘ ’
        "“": '"', "”": '"',     # “ ”
        "–": "-", "—": "-",     # – —
        "…": "...",                  # …
    })
    return text.translate(table)


def remove_accents(text: str) -> str:
    """
    Remove accents: "café naïve" -> "cafe naive".

    How: NFD splits "é" into "e" + a combining accent; we then drop every
    combining character (Unicode category "Mn" = Mark, nonspacing).

    WARNING: for German this changes words ("schön" -> "schon" means
    something else). Use it only when you know your language allows it.
    """
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


# ---------------------------------------------------------------------------
# URLs, e-mail addresses, whitespace
# ---------------------------------------------------------------------------
URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
WHITESPACE_PATTERN = re.compile(r"\s+")


def replace_urls(text: str, replacement: str = " ") -> str:
    """Replace web addresses (http://..., https://..., www....) with `replacement`."""
    return URL_PATTERN.sub(replacement, text)


def replace_emails(text: str, replacement: str = " ") -> str:
    """Replace e-mail addresses with `replacement`."""
    return EMAIL_PATTERN.sub(replacement, text)


def normalize_whitespace(text: str) -> str:
    """Turn every run of spaces, tabs and line breaks into a single space."""
    return WHITESPACE_PATTERN.sub(" ", text).strip()


# ---------------------------------------------------------------------------
# Spelling and language
# ---------------------------------------------------------------------------
_SPELLCHECKERS = {}


def correct_spelling(tokens: list, lang: str = "en") -> list:
    """
    Correct misspelled words with pyspellchecker (an offline dictionary
    method based on edit distance - the book uses a paid web API instead).

    Only lowercase alphabetic tokens unknown to the dictionary are changed.
    This is SLOW for large corpora and makes mistakes with names and slang,
    which is exactly the trade-off notebook 01 explores.
    """
    from spellchecker import SpellChecker

    if lang not in _SPELLCHECKERS:                    # build each dictionary only once
        _SPELLCHECKERS[lang] = SpellChecker(language=lang)
    checker = _SPELLCHECKERS[lang]

    unknown = checker.unknown([t for t in tokens if t.isalpha() and t.islower()])
    corrected = []
    for token in tokens:
        if token in unknown:
            suggestion = checker.correction(token)    # None if no suggestion
            corrected.append(suggestion or token)
        else:
            corrected.append(token)
    return corrected


def detect_language(text: str) -> str:
    """
    Return the ISO language code of a text ("en", "de", "fr", ...), or
    "unknown" if it cannot be decided (e.g. empty text).

    Uses `langdetect` (a port of Google's language-detection library).
    The book mentions Polyglot, which is hard to install on Windows.
    `DetectorFactory.seed = 0` makes the result deterministic: langdetect
    is randomised internally and can otherwise answer differently each run.
    """
    from langdetect import DetectorFactory, detect
    from langdetect.lang_detect_exception import LangDetectException

    DetectorFactory.seed = 0
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------
def clean_text(text: str, html: bool = True, unicode_form: str = "NFKC",
               quotes: bool = True, urls: bool = True, emails: bool = True) -> str:
    """
    The standard clean-up chain for web text such as IMDB reviews.
    Each step can be switched off with its keyword argument.

    >>> clean_text("“Great” film!<br />See www.imdb.com &amp; enjoy")
    '"Great" film! See & enjoy'
    """
    if text is None:
        return ""
    text = str(text)
    if html:
        text = strip_html(text)
    if unicode_form:
        text = normalize_unicode(text, unicode_form)
    if quotes:
        text = replace_typographic_quotes(text)
    if urls:
        text = replace_urls(text)
    if emails:
        text = replace_emails(text)
    return normalize_whitespace(text)
