"""Tests for textprep.augmentation."""

import numpy as np

from textprep import augmentation as aug

TOKENS = "the acting was not great but the music was wonderful".split()


def test_same_seed_same_result():
    a = aug.synonym_replacement(TOKENS, np.random.default_rng(1))
    b = aug.synonym_replacement(TOKENS, np.random.default_rng(1))
    assert a == b


def test_synonym_replacement_keeps_length_and_negation(rng):
    out = aug.synonym_replacement(TOKENS, rng, share=0.5)
    assert len(out) == len(TOKENS)
    assert out[3] == "not"                               # negations are protected


def test_swaps_keep_the_same_words(rng):
    assert sorted(aug.random_swap(TOKENS, rng)) == sorted(TOKENS)
    assert sorted(aug.bigram_flip(TOKENS, rng)) == sorted(TOKENS)


def test_random_deletion_never_returns_empty(rng):
    assert len(aug.random_deletion(["only"], rng, p=1.0)) == 1
    assert len(aug.random_deletion(TOKENS, rng, p=0.99)) >= 1


def test_keyboard_noise_changes_at_most_one_letter_per_word(rng):
    out = aug.keyboard_noise(TOKENS, rng, p=1.0)
    for before, after in zip(TOKENS, out):
        assert len(before) == len(after)
        assert sum(x != y for x, y in zip(before, after)) <= 1


def test_augment_dataset_sizes():
    texts, labels = ["good film", "bad film"], [1, 0]
    new_texts, new_labels = aug.augment_dataset(texts, labels, ["swap", "delete"], copies=2)
    assert len(new_texts) == len(new_labels) == 6
    assert new_texts[:2] == texts and new_labels == [1, 0, 1, 1, 0, 0]
