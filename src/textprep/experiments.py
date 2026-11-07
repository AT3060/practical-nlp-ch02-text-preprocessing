"""
experiments.py - "Evaluation" (book, Chapter 2): measuring whether a
pre-processing choice is worth it.

The book distinguishes two kinds of evaluation:
* intrinsic: judge a component by itself (e.g. "how many words does this
  lemmatizer get right?");
* extrinsic: judge it by its effect on the final task.

Here we evaluate extrinsically: each pre-processing variant feeds the SAME
downstream model - TF-IDF (unigrams + bigrams) + Logistic Regression, the
best cheap model from the Chapter 1 project - and we compare test accuracy.
"""

import json
import time

import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def tfidf_logreg(train_texts, y_train, val_texts, y_val, test_texts, y_test,
                 pretokenized: bool = True, Cs=(1, 4, 8, 16), ngram_range=(1, 2),
                 min_df: int = 2) -> dict:
    """
    Train TF-IDF + Logistic Regression, choose C on the validation set,
    and evaluate once on the test set.

    pretokenized=True : the texts are already pre-processed token strings
                        ("great film not boring"), so the vectorizer only
                        splits at spaces and changes nothing else.
    pretokenized=False: give the vectorizer raw text and let scikit-learn do
                        its own default lowercasing + tokenization (baseline).

    Returns a dict with accuracies, the chosen C, the vocabulary size,
    timings and the test predictions (for significance tests).
    """
    if pretokenized:
        # token_pattern=None silences a warning when a custom tokenizer is used
        vectorizer = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None,
                                     ngram_range=ngram_range, min_df=min_df, sublinear_tf=True)
    else:
        vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, sublinear_tf=True)

    start = time.perf_counter()
    X_train = vectorizer.fit_transform(train_texts)          # learn vocabulary on train only
    X_val, X_test = vectorizer.transform(val_texts), vectorizer.transform(test_texts)

    best = None
    for C in Cs:                                             # tune C on validation
        model = LogisticRegression(C=C, max_iter=3000).fit(X_train, y_train)
        val_acc = float((model.predict(X_val) == np.asarray(y_val)).mean())
        if best is None or val_acc > best[1]:
            best = (C, val_acc, model)
    C, val_acc, model = best
    test_pred = model.predict(X_test)

    return {
        "C": C,
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(float((test_pred == np.asarray(y_test)).mean()), 4),
        "n_features": int(X_train.shape[1]),
        "fit_seconds": round(time.perf_counter() - start, 2),
        "test_pred": test_pred.tolist(),
    }


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """
    Is the difference between two classifiers on the SAME test set real, or
    could it be chance? McNemar's exact test looks only at the reviews where
    the two models disagree:

        b = A right, B wrong      c = A wrong, B right

    If both models were equally good, each disagreement would be a coin flip,
    so b ~ Binomial(b + c, 0.5). A small p-value (e.g. < 0.05) means the
    difference is unlikely to be chance.
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_right, b_right = pred_a == y_true, pred_b == y_true
    b = int((a_right & ~b_right).sum())
    c = int((~a_right & b_right).sum())
    p_value = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": round(p_value, 4)}


def save_json(obj, path) -> None:
    """Write obj as pretty-printed JSON (creating the folder if needed)."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
