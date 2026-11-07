"""Tests for textprep.normalization."""

from conftest import needs_spacy
from textprep import normalization as norm


def test_lowercase():
    assert norm.lowercase(["Great", "FILM"]) == ["great", "film"]


def test_remove_punctuation():
    assert norm.remove_punctuation(["great", "!", "film", "...", "?!"]) == ["great", "film"]


def test_remove_digits():
    assert norm.remove_digits(["rated", "10", "of", "10"]) == ["rated", "of"]


def test_stopwords_removed():
    assert norm.remove_stopwords(["the", "film", "is", "good"]) == ["film", "good"]


def test_stopword_removal_drops_negation_by_default():
    # This is the pitfall for sentiment analysis: "not" is on NLTK's list.
    assert "not" not in norm.remove_stopwords(["not", "good"])


def test_keep_negations():
    assert norm.remove_stopwords(["this", "is", "not", "good"], keep_negations=True) == ["not", "good"]


def test_extra_stopwords():
    assert norm.remove_stopwords(["breaking", "news", "today"], extra={"news"}) == ["breaking", "today"]


def test_porter_stemmer_book_example():
    assert norm.stem(["cars", "revolution"]) == ["car", "revolut"]


def test_snowball_german():
    assert norm.stem(["Häuser", "laufen"], algorithm="snowball", lang="de") == ["haus", "lauf"]


def test_wordnet_lemmatizer_uses_pos():
    assert norm.lemmatize_wordnet(["better"], use_pos=False) == ["better"]   # treated as noun
    assert norm.lemmatize_wordnet(["movies", "were", "better"]) == ["movie", "be", "good"]


@needs_spacy
def test_spacy_lemmatizer():
    assert norm.lemmatize_spacy("The movies were running") == ["the", "movie", "be", "run"]
