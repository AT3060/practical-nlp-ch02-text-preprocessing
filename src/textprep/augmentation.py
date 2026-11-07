"""
augmentation.py - "Data Acquisition: Data augmentation" (book, Chapter 2).

When labelled data is scarce, the book suggests creating extra training
examples by slightly changing the ones we have. We implement the techniques
from the chapter that need no extra models:

    synonym_replacement   replace some words by a WordNet synonym ("great" -> "outstanding")
    bigram_flip           swap two neighbouring words ("is not" -> "not is")
    random_swap           swap two random words in the text
    random_deletion       drop each word with a small probability
    keyboard_noise        simulate typos from neighbouring keys ("fat finger" problem)

The last four, together with synonym replacement, are the "Easy Data
Augmentation" (EDA) operations (Wei & Zou, 2019) that the book cites.
Back-translation is left out: it needs a translation model.

All functions take a list of tokens and a numpy random Generator `rng`, so
every experiment is reproducible: the same seed gives the same augmented data.
"""

from functools import lru_cache

import numpy as np

from textprep.normalization import NEGATIONS
from textprep.resources import ensure_nltk_data, nltk_stopwords

# For each lowercase key, its neighbours on a QWERTY keyboard.
QWERTY_NEIGHBOURS = {
    "q": "wa", "w": "qase", "e": "wsdr", "r": "edft", "t": "rfgy", "y": "tghu",
    "u": "yhji", "i": "ujko", "o": "iklp", "p": "ol", "a": "qwsz", "s": "awedxz",
    "d": "serfcx", "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "j": "huikmn",
    "k": "jiolm", "l": "kop", "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb",
    "b": "vghn", "n": "bhjm", "m": "njk",
}


@lru_cache(maxsize=None)          # remember results: the same word is looked up many times
def _synonyms(word: str) -> tuple:
    """All single-word WordNet synonyms of `word`, without the word itself."""
    from nltk.corpus import wordnet

    ensure_nltk_data("wordnet", "omw-1.4")
    found = set()
    for synset in wordnet.synsets(word):
        for lemma in synset.lemmas():
            candidate = lemma.name().replace("_", " ").lower()
            if candidate != word and " " not in candidate and candidate.isalpha():
                found.add(candidate)
    return tuple(sorted(found))     # sorted -> deterministic order; tuple -> safe to cache


def synonym_replacement(tokens: list, rng: np.random.Generator, share: float = 0.1) -> list:
    """
    Replace about `share` of the content words with a random WordNet synonym.
    Stop words and negations are never replaced: swapping "not" for a
    "synonym" could flip the sentiment and make the label wrong.
    """
    tokens = list(tokens)
    protected = set(nltk_stopwords("en")) | NEGATIONS
    candidates = [i for i, t in enumerate(tokens) if t.isalpha() and t.lower() not in protected]
    n_replace = max(1, int(round(share * len(tokens)))) if candidates else 0
    for i in rng.permutation(candidates)[:n_replace]:
        options = _synonyms(tokens[i].lower())
        if options:
            tokens[i] = options[rng.integers(len(options))]
    return tokens


def bigram_flip(tokens: list, rng: np.random.Generator, share: float = 0.1) -> list:
    """Swap about `share` of the neighbouring word pairs (book: "bigram flipping")."""
    tokens = list(tokens)
    if len(tokens) < 2:
        return tokens
    for _ in range(max(1, int(share * len(tokens)))):
        i = int(rng.integers(len(tokens) - 1))
        tokens[i], tokens[i + 1] = tokens[i + 1], tokens[i]
    return tokens


def random_swap(tokens: list, rng: np.random.Generator, share: float = 0.1) -> list:
    """Swap about `share` of the words with another random word of the text (EDA)."""
    tokens = list(tokens)
    if len(tokens) < 2:
        return tokens
    for _ in range(max(1, int(share * len(tokens)))):
        i, j = rng.choice(len(tokens), size=2, replace=False)
        tokens[i], tokens[j] = tokens[j], tokens[i]
    return tokens


def random_deletion(tokens: list, rng: np.random.Generator, p: float = 0.1) -> list:
    """Delete each word with probability p, but always keep at least one word (EDA)."""
    if len(tokens) <= 1:
        return list(tokens)
    keep = rng.random(len(tokens)) > p              # True = keep this word
    kept = [t for t, k in zip(tokens, keep) if k]
    return kept or [tokens[int(rng.integers(len(tokens)))]]


def keyboard_noise(tokens: list, rng: np.random.Generator, p: float = 0.05) -> list:
    """
    With probability p per word, replace ONE letter by a neighbouring key on
    a QWERTY keyboard - the "fat finger" typos the book mentions.
    """
    noisy = []
    for token in tokens:
        letters = [i for i, ch in enumerate(token) if ch.lower() in QWERTY_NEIGHBOURS]
        if letters and rng.random() < p:
            i = letters[int(rng.integers(len(letters)))]
            options = QWERTY_NEIGHBOURS[token[i].lower()]
            token = token[:i] + options[int(rng.integers(len(options)))] + token[i + 1:]
        noisy.append(token)
    return noisy


# Name -> function, so experiments can choose operations by name
OPERATIONS = {
    "synonym": synonym_replacement,
    "bigram_flip": bigram_flip,
    "swap": random_swap,
    "delete": random_deletion,
    "noise": keyboard_noise,
}


def augment(tokens: list, operation: str, rng: np.random.Generator) -> list:
    """Apply one named operation to a token list."""
    return OPERATIONS[operation](tokens, rng)


def augment_dataset(texts: list, labels: list, operations, copies: int = 1, seed: int = 42):
    """
    Create `copies` augmented versions of every text and return the ORIGINAL
    data plus all new versions, with their (unchanged) labels.

    texts are whitespace-separated token strings (the output of
    Pipeline.process_many). For each new copy one operation is drawn at
    random from `operations`.

    Returns: (new_texts, new_labels), both lists.
    """
    rng = np.random.default_rng(seed)
    operations = list(operations)
    new_texts, new_labels = list(texts), list(labels)
    for text, label in zip(texts, labels):
        tokens = text.split()
        for _ in range(copies):
            op = operations[int(rng.integers(len(operations)))]
            new_texts.append(" ".join(augment(tokens, op, rng)))
            new_labels.append(label)
    return new_texts, new_labels
