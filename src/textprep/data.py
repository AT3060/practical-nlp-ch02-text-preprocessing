"""
data.py - load the IMDB Large Movie Review Dataset, the book's sentiment dataset.

The book uses this dataset (Maas et al., 2011) in Chapter 4 and downloads it
from Stanford. We do the same, but keep the reviews RAW - with their HTML
line breaks and special characters - because cleaning them is exactly what
this chapter is about.

Splits (identical to the Chapter 1 project, so results are comparable):
    train       90% of the 25,000 official training reviews  (22,500)
    validation  the other 10%                                   (2,500)
    test        a fixed, balanced sample of 5,000 of the 25,000 official test reviews
"""

import tarfile
import time
import urllib.request
from pathlib import Path

import pandas as pd

# src/textprep/data.py -> parents[0] = src/textprep, [1] = src, [2] = project root.
# This works because the package is installed in "editable" mode (pip install -e .).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

IMDB_URL = "http://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"  # as in the book
HF_MIRROR = "stanfordnlp/imdb"            # the same dataset on the Hugging Face Hub (fallback)
VALIDATION_SHARE = 0.10
EVAL_TEST_SIZE = 5000                     # None = use all 25,000 test reviews
RANDOM_STATE = 42
LABEL_NAMES = {0: "negative", 1: "positive"}


def _download_from_stanford(attempts: int = 3) -> pd.DataFrame:
    """
    Download the original archive (~84 MB) and read the 50,000 labelled reviews.
    The Stanford server sometimes drops connections, so we try up to
    `attempts` times, waiting a few seconds between tries.
    """
    archive = DATA_DIR / "aclImdb_v1.tar.gz"
    for attempt in range(1, attempts + 1):
        try:
            print(f"Downloading {IMDB_URL} (about 84 MB), attempt {attempt}/{attempts} ...")
            urllib.request.urlretrieve(IMDB_URL, archive)
            break
        except Exception as error:
            print(f"  failed: {error}")
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)

    rows = []
    # Read the small .txt files directly from the compressed archive.
    # Paths look like: aclImdb/train/pos/0_9.txt  (id_rating.txt)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            parts = member.name.split("/")
            if (member.isfile() and len(parts) == 4 and parts[1] in ("train", "test")
                    and parts[2] in ("pos", "neg") and parts[3].endswith(".txt")):
                rating = int(parts[3].rsplit("_", 1)[1].split(".")[0])   # "0_9.txt" -> 9
                rows.append({
                    "split": parts[1],
                    "text": tar.extractfile(member).read().decode("utf-8"),
                    "label": 1 if parts[2] == "pos" else 0,
                    "rating": rating,            # the user's star rating (1-10)
                })
    archive.unlink()                             # the CSV cache below is enough
    return pd.DataFrame(rows)


def _download_from_hf_mirror() -> pd.DataFrame:
    """Fallback: the same reviews from the Hugging Face Hub (no star ratings there)."""
    from datasets import load_dataset

    print(f"Downloading the mirror '{HF_MIRROR}' from the Hugging Face Hub ...")
    hf = load_dataset(HF_MIRROR)
    frames = []
    for split in ("train", "test"):
        df = hf[split].to_pandas()[["text", "label"]]
        df["split"] = split
        df["rating"] = pd.NA
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_imdb() -> dict:
    """
    Return {"train": df, "validation": df, "test": df} with the RAW review text.

    Columns: text (str, raw), label (0 = negative, 1 = positive),
             rating (int 1-10 from Stanford; empty if the mirror was used).

    The first call downloads the data and caches it in data/imdb_raw_*.csv;
    later calls read the cache (fast, offline).
    """
    from sklearn.model_selection import train_test_split

    train_csv, test_csv = DATA_DIR / "imdb_raw_train.csv", DATA_DIR / "imdb_raw_test.csv"
    if not (train_csv.exists() and test_csv.exists()):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        try:
            df = _download_from_stanford()
        except Exception as error:
            print(f"Stanford download failed ({error}). Trying the mirror ...")
            df = _download_from_hf_mirror()
        df[df["split"] == "train"].drop(columns="split").to_csv(train_csv, index=False)
        df[df["split"] == "test"].drop(columns="split").to_csv(test_csv, index=False)
        print(f"Saved a local copy to: {DATA_DIR}")

    # keep_default_na=False: an (unlikely) review text "NA" stays a string
    full_train = pd.read_csv(train_csv, keep_default_na=False, na_values={"rating": [""]})
    full_test = pd.read_csv(test_csv, keep_default_na=False, na_values={"rating": [""]})

    train, val = train_test_split(full_train, test_size=VALIDATION_SHARE,
                                  stratify=full_train["label"], random_state=RANDOM_STATE)
    if EVAL_TEST_SIZE is not None and EVAL_TEST_SIZE < len(full_test):
        test, _ = train_test_split(full_test, train_size=EVAL_TEST_SIZE,
                                   stratify=full_test["label"], random_state=RANDOM_STATE)
    else:
        test = full_test
    return {"train": train.reset_index(drop=True),
            "validation": val.reset_index(drop=True),
            "test": test.reset_index(drop=True)}
