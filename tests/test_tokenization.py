"""Tests for textprep.tokenization."""

import pytest

from conftest import needs_spacy
from textprep import tokenization


def test_regex_tokenizer_drops_punctuation_keeps_contractions():
    assert tokenization.tokenize("It isn't GREAT, but fun!") == ["It", "isn't", "GREAT", "but", "fun"]


def test_regex_tokenizer_handles_umlauts():
    assert tokenization.tokenize("Schöne Grüße") == ["Schöne", "Grüße"]


def test_nltk_tokenizer_splits_negation():
    assert "n't" in tokenization.tokenize("It isn't good.", method="nltk")


def test_nltk_sentences_respect_abbreviations():
    text = "Mr. Smith loved it. I did not."
    assert tokenization.split_sentences(text) == ["Mr. Smith loved it.", "I did not."]


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        tokenization.tokenize("text", method="magic")


@needs_spacy
def test_spacy_tokenizer():
    assert tokenization.tokenize("Don't stop!", method="spacy") == ["Do", "n't", "stop", "!"]
