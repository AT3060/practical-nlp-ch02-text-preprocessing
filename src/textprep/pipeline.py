"""
pipeline.py - chain the cleaning and pre-processing steps, driven by a config.

The book (Chapter 2) recommends: "prepare a sequential list of pre-processing
tasks to be done after having a clear understanding of how to process our
data". This module turns that advice into code:

    1. A PipelineConfig says WHICH steps to run (e.g. read from a YAML file).
    2. A Pipeline runs them in a fixed, sensible ORDER:

       clean text  ->  tokenize (or spaCy-lemmatize)  ->  WordNet-lemmatize
       ->  lowercase  ->  spelling  ->  drop punctuation / digits / stop words
       ->  stem

    The order follows the book's rules:
      * lemmatize BEFORE lowercasing or removing tokens (the tagger needs the
        full, intact sentence to find each word's part of speech);
      * lowercase BEFORE stemming.

Because every experiment is just a different config, notebook 03 can compare
many pre-processing variants with the same code - and anyone can reproduce a
result from its YAML file.
"""

from dataclasses import asdict, dataclass, fields
from pathlib import Path

from textprep import cleaning, normalization, tokenization
from textprep.resources import load_spacy

# Allowed values for the config options that are not simple True/False
TOKENIZERS = ("regex", "nltk", "spacy")
STOPWORD_MODES = ("keep", "remove", "keep_negations")
NORMALIZERS = ("none", "porter", "snowball", "wordnet", "spacy")


@dataclass
class PipelineConfig:
    """
    All options of a pre-processing pipeline. The defaults are a sensible
    starting point for English web text.

    A @dataclass automatically creates __init__, __repr__ and __eq__ from the
    annotated fields below, so PipelineConfig(lowercase=False) just works.
    """

    name: str = "custom"            # a label, used in results tables
    lang: str = "en"                # "en" or "de"
    # --- text extraction and cleanup ---
    clean: bool = True              # run cleaning.clean_text (HTML, Unicode, URLs, whitespace)
    # --- pre-processing ---
    tokenizer: str = "nltk"         # "regex", "nltk" or "spacy"
    lowercase: bool = True
    spelling: bool = False          # pyspellchecker - slow, off by default
    remove_punctuation: bool = True
    remove_digits: bool = False
    stopwords: str = "keep"         # "keep", "remove", or "keep_negations"
    normalizer: str = "none"        # "none", "porter", "snowball", "wordnet", "spacy"

    def __post_init__(self):
        """Check the values right away, so a typo in a YAML file fails early and clearly."""
        checks = [("tokenizer", TOKENIZERS), ("stopwords", STOPWORD_MODES),
                  ("normalizer", NORMALIZERS), ("lang", ("en", "de"))]
        for field_name, allowed in checks:
            value = getattr(self, field_name)
            if value not in allowed:
                raise ValueError(f"{field_name}={value!r} is not allowed. Choose one of {allowed}.")
        if self.normalizer == "wordnet" and self.lang != "en":
            raise ValueError("WordNet lemmatization is only available for English.")
        if self.normalizer == "porter" and self.lang != "en":
            raise ValueError("The Porter stemmer is English-only; use normalizer='snowball'.")


class Pipeline:
    """
    A configured text pre-processing pipeline.

    >>> pipe = Pipeline.from_dict({"stopwords": "keep_negations", "normalizer": "porter"})
    >>> pipe.process("The actors weren't convincing.<br />Boring!")
    ['actor', "n't", 'convinc', 'bore']
    """

    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig()

    # ----- constructors ----------------------------------------------------
    @classmethod
    def from_dict(cls, options: dict) -> "Pipeline":
        """Build a pipeline from a plain dictionary, e.g. one loaded from YAML or JSON."""
        known = {f.name for f in fields(PipelineConfig)}
        unknown = set(options) - known
        if unknown:
            raise ValueError(f"Unknown config option(s): {sorted(unknown)}. Allowed: {sorted(known)}")
        return cls(PipelineConfig(**options))

    @classmethod
    def from_yaml(cls, path) -> "Pipeline":
        """Build a pipeline from a YAML file such as configs/c_stopwords_keep_negations.yaml."""
        import yaml

        with open(path, encoding="utf-8") as f:
            options = yaml.safe_load(f) or {}
        options.setdefault("name", Path(path).stem)
        return cls.from_dict(options)

    def to_dict(self) -> dict:
        return asdict(self.config)

    def describe(self) -> str:
        """A one-line, human-readable summary of the active steps."""
        c = self.config
        steps = []
        if c.clean:
            steps.append("clean")
        steps.append("spaCy lemmas" if c.normalizer == "spacy" else f"{c.tokenizer} tokens")
        if c.normalizer == "wordnet":
            steps.append("WordNet lemmas")
        if c.lowercase:
            steps.append("lowercase")
        if c.spelling:
            steps.append("spelling")
        if c.remove_punctuation:
            steps.append("-punctuation")
        if c.remove_digits:
            steps.append("-digits")
        if c.stopwords != "keep":
            steps.append("-stopwords" + (" (keep negations)" if c.stopwords == "keep_negations" else ""))
        if c.normalizer in ("porter", "snowball"):
            steps.append(f"{c.normalizer} stems")
        return " -> ".join(steps)

    def __repr__(self):
        return f"Pipeline({self.config.name!r}: {self.describe()})"

    # ----- processing ------------------------------------------------------
    def _first_tokens(self, text: str, doc=None) -> list:
        """Step 2: turn the cleaned text into a first list of tokens (or lemmas)."""
        c = self.config
        if c.normalizer == "spacy":
            doc = doc if doc is not None else load_spacy(c.lang, ("parser", "ner"))(text)
            return [t.lemma_ for t in doc if not t.is_space]
        tokens = tokenization.tokenize(text, method=c.tokenizer, lang=c.lang)
        if c.normalizer == "wordnet":
            tokens = normalization.lemmatize_wordnet(tokens)
        return tokens

    def _finish(self, tokens: list) -> list:
        """Steps 3-5: lowercase, spelling, filters, stemming."""
        c = self.config
        if c.lowercase:
            tokens = normalization.lowercase(tokens)
        if c.spelling:
            tokens = cleaning.correct_spelling(tokens, lang=c.lang)
        if c.remove_punctuation:
            tokens = normalization.remove_punctuation(tokens)
        if c.remove_digits:
            tokens = normalization.remove_digits(tokens)
        if c.stopwords != "keep":
            tokens = normalization.remove_stopwords(
                tokens, lang=c.lang, keep_negations=(c.stopwords == "keep_negations"))
        if c.normalizer in ("porter", "snowball"):
            tokens = normalization.stem(tokens, algorithm=c.normalizer, lang=c.lang)
        return tokens

    def process(self, text: str) -> list:
        """Run the whole pipeline on ONE text and return the list of tokens."""
        if self.config.clean:
            text = cleaning.clean_text(text)
        return self._finish(self._first_tokens(text))

    def process_to_string(self, text: str) -> str:
        """Same as process(), but joined with spaces - handy as input for TfidfVectorizer."""
        return " ".join(self.process(text))

    def process_many(self, texts, as_strings: bool = True, progress: bool = False,
                     batch_size: int = 64) -> list:
        """
        Process many texts. For spaCy lemmatization, nlp.pipe() processes the
        texts in batches, which is several times faster than one by one.

        progress=True shows a progress bar (needs the tqdm package).
        """
        texts = list(texts)
        if self.config.clean:
            texts = [cleaning.clean_text(t) for t in texts]

        if self.config.normalizer == "spacy":
            nlp = load_spacy(self.config.lang, ("parser", "ner"))
            docs = nlp.pipe(texts, batch_size=batch_size)
            items = ((t, d) for t, d in zip(texts, docs))
        else:
            items = ((t, None) for t in texts)

        if progress:
            from tqdm.auto import tqdm
            items = tqdm(items, total=len(texts), desc=self.config.name)

        results = []
        for text, doc in items:
            tokens = self._finish(self._first_tokens(text, doc))
            results.append(" ".join(tokens) if as_strings else tokens)
        return results
