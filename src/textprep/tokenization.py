"""
tokenization.py - "Pre-Processing: Preliminaries" (book, Chapter 2).

Two basic steps come before everything else:

1. Sentence segmentation: split a text into sentences.
   Harder than "split at every dot": "Mr. Smith paid $3.50 at 9 a.m." contains
   four dots but is one sentence.
2. Word tokenization: split a sentence into tokens (words, punctuation, ...).
   Also harder than "split at spaces": "isn't" -> "is" + "n't"? "U.S." -> one token?

We offer three tokenizers of increasing sophistication, so notebook 02 can
compare them on real reviews:

    "regex"  a single regular expression (fast, simple, our Chapter 1 tokenizer)
    "nltk"   NLTK's word_tokenize (Penn Treebank rules, as used in the book)
    "spacy"  spaCy's rule-based tokenizer with language-specific exceptions
"""

import re

from textprep.resources import ensure_nltk_data, load_spacy

# Letters (incl. umlauts and accents) or digits, optionally with an apostrophe
# part ("it's", "n't"). [^\W_] means "a word character, but not underscore".
REGEX_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)?")


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------
def split_sentences(text: str, method: str = "nltk", lang: str = "en") -> list:
    """
    Split a text into a list of sentences.

    method="nltk"  : the pre-trained Punkt model (the book's sent_tokenize)
    method="spacy" : spaCy's dependency parser decides sentence boundaries
    """
    if method == "nltk":
        from nltk.tokenize import sent_tokenize

        ensure_nltk_data("punkt_tab")
        return sent_tokenize(text, language={"en": "english", "de": "german"}[lang])
    if method == "spacy":
        nlp = load_spacy(lang)
        return [sent.text for sent in nlp(text).sents]
    raise ValueError(f"Unknown sentence method: {method!r}. Use 'nltk' or 'spacy'.")


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------
def tokenize(text: str, method: str = "regex", lang: str = "en") -> list:
    """
    Split a text into word tokens.

    >>> tokenize("It isn't GREAT, but fun!")
    ['It', "isn't", 'GREAT', 'but', 'fun']
    >>> tokenize("It isn't GREAT, but fun!", method="nltk")
    ['It', 'is', "n't", 'GREAT', ',', 'but', 'fun', '!']

    Note the differences: the regex tokenizer drops punctuation and keeps
    "isn't" together; NLTK keeps punctuation as separate tokens and splits
    the negation "n't" off (useful: "n't" can then be treated like "not").
    """
    if method == "regex":
        return REGEX_TOKEN.findall(text.replace("’", "'"))
    if method == "nltk":
        from nltk.tokenize import word_tokenize

        ensure_nltk_data("punkt_tab")
        return word_tokenize(text, language={"en": "english", "de": "german"}[lang])
    if method == "spacy":
        # Only the tokenizer is needed, so we skip the slower statistical parts.
        nlp = load_spacy(lang)
        return [token.text for token in nlp.make_doc(text)]
    raise ValueError(f"Unknown tokenizer: {method!r}. Use 'regex', 'nltk' or 'spacy'.")
