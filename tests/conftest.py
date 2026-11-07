"""
conftest.py - shared setup for all tests. pytest loads this file automatically.

Fixtures are reusable pieces of test setup. A function marked with
@pytest.fixture can be requested by any test simply by naming it as an
argument, e.g.  def test_something(rng): ...
"""

import numpy as np
import pytest

from textprep.resources import ensure_nltk_data


@pytest.fixture(scope="session", autouse=True)
def nltk_data():
    """Download the NLTK data packages once per test run (autouse = for every test)."""
    ensure_nltk_data("stopwords", "punkt_tab", "wordnet", "omw-1.4", "averaged_perceptron_tagger_eng")


@pytest.fixture
def rng():
    """A fresh random generator with a fixed seed, so random tests are reproducible."""
    return np.random.default_rng(0)


def spacy_model_available(name: str = "en_core_web_sm") -> bool:
    """True if the spaCy model is installed. Tests that need it are skipped otherwise."""
    try:
        import spacy
        spacy.load(name)
        return True
    except Exception:
        return False


# A marker that skips a test when the English spaCy model is missing:
#     @needs_spacy
#     def test_...():
needs_spacy = pytest.mark.skipif(not spacy_model_available(),
                                 reason="spaCy model en_core_web_sm not installed")
