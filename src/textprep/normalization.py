"""
normalization.py - "Pre-Processing: Frequent Steps" (book, Chapter 2).

After tokenization, these steps reduce the number of different tokens, so a
model sees fewer, more frequent features:

    lowercase             "Great" and "great" become the same token
    remove_punctuation    drop "!", ",", "..." tokens
    remove_digits         drop "10", "2005" tokens
    remove_stopwords      drop very frequent words ("the", "a", "is" ...)
    stem                  rule-based suffix removal:  "movies" -> "movi"
    lemmatize_wordnet     dictionary base form:       "movies" -> "movie", "better" -> "good"
    lemmatize_spacy       base form using the context of the whole sentence

As the book stresses: none of these steps is mandatory, and the right choice
depends on the task. Notebook 03 measures which ones actually help sentiment
classification on IMDB.
"""

import string

from textprep.resources import ensure_nltk_data, load_spacy, nltk_stopwords

# Every character in string.punctuation: !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
PUNCTUATION = set(string.punctuation) | {"``", "''", "...", "--", "…", "“", "”", "‘", "’"}

# Words that express negation. For SENTIMENT they are anything but "noise":
# "not good" and "good" have opposite meanings. NLTK's English stop-word list
# contains most of them, which is why plain stop-word removal can hurt here.
NEGATIONS = frozenset({
    "no", "not", "nor", "never", "none", "nothing", "nobody", "neither", "n't",
    "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "haven't", "hasn't", "hadn't", "won't", "wouldn't", "can't", "couldn't",
    "shouldn't", "mustn't", "needn't", "mightn't", "shan't", "ain't",
    "don", "doesn", "didn", "isn", "aren", "wasn", "weren", "haven", "hasn",
    "hadn", "won", "wouldn", "couldn", "shouldn", "mustn", "needn", "mightn", "shan",
    # German
    "nicht", "kein", "keine", "keinen", "keinem", "keiner", "nie", "niemals", "nichts",
})


# ---------------------------------------------------------------------------
# Simple filters
# ---------------------------------------------------------------------------
def lowercase(tokens: list) -> list:
    """['Great', 'FILM'] -> ['great', 'film']"""
    return [t.lower() for t in tokens]


def is_punctuation(token: str) -> bool:
    """True if the token consists only of punctuation characters, e.g. '!' or '?!'."""
    return token in PUNCTUATION or all(ch in PUNCTUATION for ch in token)


def remove_punctuation(tokens: list) -> list:
    """['great', '!', 'film', '...'] -> ['great', 'film']"""
    return [t for t in tokens if not is_punctuation(t)]


def remove_digits(tokens: list) -> list:
    """['rated', '10', 'out', 'of', '10'] -> ['rated', 'out', 'of']"""
    return [t for t in tokens if not t.isdigit()]


def remove_stopwords(tokens: list, lang: str = "en", keep_negations: bool = False,
                     extra: set = None) -> list:
    """
    Remove NLTK stop words (comparison is case-insensitive).

    keep_negations=True keeps "not", "no", "n't", "never", ... even though
    they are on NLTK's list - important for sentiment analysis.
    extra: additional, task-specific stop words (the book's example: "news"
    can be a stop word for news classification, but not for other tasks).
    """
    stops = set(nltk_stopwords(lang))
    if extra:
        stops |= {w.lower() for w in extra}
    if keep_negations:
        stops -= NEGATIONS
    return [t for t in tokens if t.lower() not in stops]


# ---------------------------------------------------------------------------
# Stemming
# ---------------------------------------------------------------------------
_STEMMERS = {}


def stem(tokens: list, algorithm: str = "porter", lang: str = "en") -> list:
    """
    Reduce words to their stem with fixed suffix rules (no dictionary).

    algorithm="porter"   : the classic Porter stemmer (English only, as in the book)
    algorithm="snowball" : the improved "Porter2" family; also supports German

    >>> stem(["cars", "revolution", "better"])
    ['car', 'revolut', 'better']

    The stems are not always real words ("revolut"), and "better" is not
    related to "good" - that needs lemmatization.
    """
    from nltk.stem import PorterStemmer, SnowballStemmer

    key = (algorithm, lang)
    if key not in _STEMMERS:
        if algorithm == "porter":
            _STEMMERS[key] = PorterStemmer()
        elif algorithm == "snowball":
            _STEMMERS[key] = SnowballStemmer({"en": "english", "de": "german"}[lang])
        else:
            raise ValueError(f"Unknown stemmer: {algorithm!r}. Use 'porter' or 'snowball'.")
    stemmer = _STEMMERS[key]
    return [stemmer.stem(t) for t in tokens]


# ---------------------------------------------------------------------------
# Lemmatization
# ---------------------------------------------------------------------------
def _wordnet_pos(treebank_tag: str) -> str:
    """
    Translate a Penn Treebank POS tag (from nltk.pos_tag) into WordNet's 4 classes.
    JJ* -> adjective "a", VB* -> verb "v", RB* -> adverb "r", everything else -> noun "n".
    """
    if treebank_tag.startswith("J"):
        return "a"
    if treebank_tag.startswith("V"):
        return "v"
    if treebank_tag.startswith("R"):
        return "r"
    return "n"


def lemmatize_wordnet(tokens: list, use_pos: bool = True) -> list:
    """
    Lemmatize English tokens with NLTK's WordNet lemmatizer (as in the book).

    WordNet needs to know the part of speech: "better" as an ADJECTIVE -> "good",
    but as a noun it stays "better". With use_pos=True we first tag every token
    with nltk.pos_tag, which is slower but much more accurate.

    >>> lemmatize_wordnet(["The", "movies", "were", "better"])
    ['The', 'movie', 'be', 'good']
    """
    from nltk import pos_tag
    from nltk.stem import WordNetLemmatizer

    ensure_nltk_data("wordnet", "omw-1.4")
    lemmatizer = WordNetLemmatizer()
    if not use_pos:
        return [lemmatizer.lemmatize(t) for t in tokens]
    ensure_nltk_data("averaged_perceptron_tagger_eng")
    return [lemmatizer.lemmatize(tok, _wordnet_pos(tag)) for tok, tag in pos_tag(tokens)]


def lemmatize_spacy(text: str, lang: str = "en") -> list:
    """
    Tokenize AND lemmatize a whole text with spaCy.

    This takes the raw text (not a token list), because spaCy's tagger looks
    at the full sentence to decide each word's part of speech. That's why
    the book says: don't remove tokens or lowercase before lemmatization.
    """
    nlp = load_spacy(lang, disable=("parser", "ner"))
    return [token.lemma_ for token in nlp(text) if not token.is_space]
