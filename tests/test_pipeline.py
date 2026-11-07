"""Tests for textprep.pipeline."""

from pathlib import Path

import pytest

from conftest import needs_spacy
from textprep import Pipeline, PipelineConfig

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_default_pipeline():
    tokens = Pipeline().process("The film was GREAT!<br />Loved it.")
    assert tokens == ["the", "film", "was", "great", "loved", "it"]


def test_keep_negations_and_stemming():
    pipe = Pipeline.from_dict({"stopwords": "keep_negations", "normalizer": "porter"})
    assert pipe.process("The actors weren't convincing.<br />Boring!") == ["actor", "n't", "convinc", "bore"]


def test_process_many_returns_strings():
    out = Pipeline().process_many(["Good film.", "Bad film!"])
    assert out == ["good film", "bad film"]


def test_invalid_option_value_raises():
    with pytest.raises(ValueError):
        PipelineConfig(stopwords="sometimes")


def test_unknown_option_raises():
    with pytest.raises(ValueError):
        Pipeline.from_dict({"lowercse": True})          # typo must not be silently ignored


def test_porter_only_for_english():
    with pytest.raises(ValueError):
        PipelineConfig(lang="de", normalizer="porter")


def test_describe():
    pipe = Pipeline.from_dict({"stopwords": "remove", "normalizer": "snowball"})
    assert pipe.describe() == "clean -> nltk tokens -> lowercase -> -punctuation -> -stopwords -> snowball stems"


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_config_file_is_valid(path):
    # parametrize runs this test once for every YAML file in configs/
    pipe = Pipeline.from_yaml(path)
    assert pipe.config.name == path.stem


@needs_spacy
def test_spacy_lemma_pipeline_batch_equals_single():
    pipe = Pipeline.from_dict({"normalizer": "spacy"})
    texts = ["The movies were better than expected.", "I loved the actors!"]
    assert pipe.process_many(texts, as_strings=False) == [pipe.process(t) for t in texts]
