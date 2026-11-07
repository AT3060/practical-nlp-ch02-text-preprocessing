"""
resources.py - Load external language resources once, with clear error messages.

Two libraries need extra files that are NOT installed by `pip install`:

* NLTK needs data packages (stop-word lists, WordNet, the Punkt sentence
  splitter, a POS tagger). They are downloaded once into your user folder
  (e.g. C:\\Users\\<you>\\AppData\\Roaming\\nltk_data on Windows).
* spaCy needs a trained language model, installed with e.g.
      python -m spacy download en_core_web_sm

Loading these resources is slow, so we cache them: the first call loads,
every later call returns the same object. `functools.lru_cache` does exactly
that - it remembers the return value for each set of arguments.
"""

from functools import lru_cache

# Which NLTK data package is needed for which feature.
NLTK_PACKAGES = {
    "stopwords": "corpora/stopwords",                 # stop-word lists (many languages)
    "punkt_tab": "tokenizers/punkt_tab",              # sentence splitter
    "wordnet": "corpora/wordnet",                     # dictionary for lemmas and synonyms
    "omw-1.4": "corpora/omw-1.4",                     # Open Multilingual WordNet (needed by wordnet)
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",  # POS tagger
}

# Our language codes -> spaCy's small model names
SPACY_MODELS = {"en": "en_core_web_sm", "de": "de_core_news_sm"}


_CHECKED = set()          # packages already confirmed in this Python session


def _nltk_package_present(path: str) -> bool:
    """
    True if an NLTK data package is installed, either unpacked as a folder
    (e.g. corpora/wordnet) or only as its zip file (corpora/wordnet.zip).
    On some systems - Windows in particular - nltk.download() keeps only
    the .zip, which NLTK can read directly, so we must accept both forms.
    """
    import nltk

    for candidate in (path, path + ".zip"):
        try:
            nltk.data.find(candidate)               # raises LookupError if missing
            return True
        except LookupError:
            continue
    return False


def ensure_nltk_data(*names: str) -> None:
    """
    Make sure the given NLTK data packages are available; download them if not.

    Example: ensure_nltk_data("stopwords", "wordnet")

    The download message goes to stderr (the error stream), not stdout, so it
    never mixes with a function's normal output - e.g. in docstring tests.
    """
    import sys

    import nltk

    for name in names:
        if name in _CHECKED:                        # already confirmed: nothing to do
            continue
        if not _nltk_package_present(NLTK_PACKAGES[name]):
            print(f"Downloading NLTK data package '{name}' (only needed once) ...", file=sys.stderr)
            nltk.download(name, quiet=True)
        _CHECKED.add(name)


@lru_cache(maxsize=None)
def load_spacy(lang: str = "en", disable: tuple = ()):
    """
    Load (and cache) a spaCy model for the given language.

    `disable` switches off pipeline components we don't need, e.g.
    ("parser", "ner") makes lemmatization several times faster.
    A tuple is used (not a list) because lru_cache needs hashable arguments.
    """
    import spacy

    model_name = SPACY_MODELS[lang]
    try:
        return spacy.load(model_name, disable=list(disable))
    except OSError as error:                          # model not installed
        raise OSError(
            f"The spaCy model '{model_name}' is not installed.\n"
            f"Install it with:  python -m spacy download {model_name}"
        ) from error


@lru_cache(maxsize=None)
def nltk_stopwords(lang: str = "en") -> frozenset:
    """Return NLTK's stop-word list for 'en' (english) or 'de' (german) as a frozenset."""
    from nltk.corpus import stopwords

    ensure_nltk_data("stopwords")
    names = {"en": "english", "de": "german"}
    return frozenset(stopwords.words(names[lang]))
