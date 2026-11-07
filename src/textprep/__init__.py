"""
textprep - a small, tested text pre-processing toolkit.

Companion project to Chapter 2 ("NLP Pipeline") of
*Practical Natural Language Processing* (Vajjala et al., O'Reilly 2020).

The package mirrors the steps of the pipeline described in the chapter:

    textprep.cleaning       -> "Text Extraction and Cleanup"
                               (HTML parsing, Unicode normalization, spelling, ...)
    textprep.tokenization   -> "Pre-Processing: Preliminaries"
                               (sentence segmentation, word tokenization)
    textprep.normalization  -> "Pre-Processing: Frequent Steps"
                               (lowercasing, stop words, punctuation, digits,
                                stemming, lemmatization)
    textprep.pipeline       -> all steps chained together, driven by a config
    textprep.augmentation   -> "Data Acquisition: Data augmentation"
    textprep.data           -> loading the IMDB dataset (the book's sentiment data)
    textprep.experiments    -> extrinsic evaluation with TF-IDF + Logistic Regression

Typical use:

    >>> from textprep import Pipeline
    >>> pipe = Pipeline.from_dict({"lowercase": True, "stopwords": "keep_negations"})
    >>> pipe.process("This movie was NOT good.<br /><br />Really!")
    ['movie', 'not', 'good', 'really']
"""

# The names below can be imported directly from the package, e.g.
#     from textprep import Pipeline, clean_text
# instead of the longer
#     from textprep.pipeline import Pipeline
from textprep.cleaning import clean_text, strip_html, normalize_unicode
from textprep.pipeline import Pipeline, PipelineConfig

__version__ = "0.1.0"
__all__ = ["Pipeline", "PipelineConfig", "clean_text", "strip_html", "normalize_unicode"]
