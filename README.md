# textprep: The NLP Pipeline, Built and Tested

[![tests](https://github.com/AT3060/practical-nlp-ch02-text-preprocessing/actions/workflows/tests.yml/badge.svg)](https://github.com/AT3060/practical-nlp-ch02-text-preprocessing/actions/workflows/tests.yml)

**Practical NLP series · Chapter 2.** A hands-on companion to Chapter 2 (*"NLP Pipeline"*) of
[*Practical Natural Language Processing*](https://www.oreilly.com/library/view/practical-natural-language/9781492054047/)
(Vajjala, Majumder, Gupta & Surana, O'Reilly 2020).

The chapter describes the generic pipeline behind almost every NLP system:

```
Data acquisition → Text extraction & cleanup → Pre-processing → Feature engineering → Modeling → Evaluation → Deployment & monitoring
```

This project turns the first stages into **`textprep`**, a small, installable and tested Python package. It then uses the package on the **raw IMDB Large Movie Review Dataset** (the book's sentiment dataset) to answer a practical question: **which pre-processing steps actually improve a classifier?**

## What's inside

| Module | Pipeline stage (book section) | Main tools |
|---|---|---|
| `textprep.cleaning` | Text extraction & cleanup: HTML, Unicode, URLs, spelling, language detection | BeautifulSoup, `unicodedata`, pyspellchecker, langdetect |
| `textprep.tokenization` | Pre-processing preliminaries: sentence and word tokenization | regex, NLTK, spaCy |
| `textprep.normalization` | Frequent steps: lowercasing, punctuation, digits, stop words (optionally keeping negations), stemming, lemmatization | NLTK (Porter, Snowball, WordNet), spaCy |
| `textprep.pipeline` | All steps chained in the book's recommended order, configured by YAML files | dataclasses, PyYAML |
| `textprep.augmentation` | Data augmentation: synonyms, bigram flipping, EDA swap/delete, keyboard noise | WordNet, NumPy |
| `textprep.data` | Raw IMDB from the book's Stanford link (Hugging Face mirror as fallback) | pandas |
| `textprep.experiments` | Extrinsic evaluation: TF-IDF + Logistic Regression, McNemar's significance test | scikit-learn, SciPy |

**Quality:** 64 tests with `pytest`, including docstring examples. They run automatically on every push and Pull Request via **GitHub Actions**, on Python 3.11 and 3.12.

### Quick example

```python
from textprep import Pipeline

pipe = Pipeline.from_dict({"stopwords": "keep_negations", "normalizer": "porter"})
pipe.process("The actors weren't convincing.<br />Boring!")
# ['actor', "n't", 'convinc', 'bore']

pipe = Pipeline.from_yaml("configs/09_spacy_lemmas.yaml")
pipe.describe()
# 'clean -> spaCy lemmas -> lowercase -> -punctuation'
```

## Notebooks

| Notebook | Content |
|---|---|
| [01_text_extraction_and_cleanup](notebooks/01_text_extraction_and_cleanup.ipynb) | How labels were derived from star ratings, measuring "dirt" in raw reviews, BeautifulSoup vs. regex, Unicode/NFKC, spelling correction and its pitfalls, language detection |
| [02_preprocessing](notebooks/02_preprocessing.ipynb) | Sentence and word tokenizers compared, the stop-word trap for sentiment, stemming vs. lemmatization (vocabulary and speed), POS tags, dependency trees, NER, the YAML-driven pipeline, German |
| [03_preprocessing_experiment](notebooks/03_preprocessing_experiment.ipynb) | 11 pre-processing variants, same model and data, test accuracy and McNemar significance |
| [04_data_augmentation](notebooks/04_data_augmentation.ipynb) | Augmentation with 100–1,000 labelled reviews, 3 random subsets per setting |

## Results

### 1 · Which pre-processing steps help? (notebook 03)

Same model for every variant: TF-IDF (unigrams + bigrams) + Logistic Regression, C tuned on the validation set. IMDB split: 22,500 train / 2,500 validation / 5,000 test. Configs 04–09 each change **one** step compared with the base config 03. *p* is McNemar's test against the base.

| Config | Steps | Test accuracy | Δ vs base (pts) | p | Features |
|---|---|---:|---:|---:|---:|
| 00_raw_sklearn | raw text → sklearn defaults | 0.9046 | −0.40 | 0.126 | 404,296 |
| 00_clean_sklearn | clean → sklearn defaults (= Chapter 1) | 0.9042 | −0.44 | 0.101 | 402,181 |
| 01_clean_only | clean → NLTK tokens | 0.9026 | −0.60 | 0.036 | 435,478 |
| 02_lowercase | … → lowercase | 0.9068 | −0.18 | 0.507 | 413,149 |
| **03_no_punctuation (base)** | … → lowercase → −punctuation | **0.9086** | 0 | – | 396,685 |
| 04_no_digits | base → −digits | 0.9088 | +0.02 | 1.000 | 393,398 |
| 05_stopwords_removed | base → −stop words | 0.8994 | −0.92 | 0.006 | 317,045 |
| 06_stopwords_keep_negations | base → −stop words, keep negations | 0.8984 | −1.02 | 0.002 | 320,169 |
| 07_porter_stemming | base → Porter stems | 0.9046 | −0.40 | 0.145 | 363,010 |
| 08_wordnet_lemmas | WordNet lemmas instead of tokens | 0.9004 | −0.82 | 0.004 | 362,079 |
| 09_spacy_lemmas | spaCy lemmas instead of tokens | 0.8994 | −0.92 | 0.002 | 359,008 |

![Pre-processing experiment](figures/preprocessing_experiment.png)

### 2 · Does data augmentation replace missing labels? (notebook 04)

Same model, trained on 100–1,000 original reviews; each augmentation setting adds two augmented copies per review (3× the training texts). Mean test accuracy over 3 random subsets:

| Original reviews | No augmentation | Synonyms | EDA (swap + delete) | All five operations |
|---:|---:|---:|---:|---:|
| 100 | **0.7314** | 0.7267 | 0.7298 | 0.7294 |
| 250 | 0.7755 | 0.7750 | 0.7777 | **0.7779** |
| 500 | 0.8093 | **0.8104** | 0.8085 | 0.8098 |
| 1,000 | 0.8383 | 0.8392 | **0.8438** | 0.8416 |

![Augmentation experiment](figures/augmentation.png)

Full numbers: [`results/`](results/).

### Key findings

- **Light pre-processing wins.** Cleanup, tokenization, lowercasing and punctuation removal give the best accuracy (0.9086). No further step improves on it.
- **Removing stop words hurts** (−0.9 points, p = 0.006), even though it shrinks the vocabulary by 20 %. **Keeping negations does not rescue it** (−1.0 points): other stop words such as *but*, *too*, *very* and *only* also carry sentiment, especially inside bigrams.
- **Lemmatization hurts and is expensive.** WordNet (−0.8) and spaCy (−0.9) are both significantly worse than the base, and spaCy needed about 50 minutes of pre-processing versus 3–11 minutes for the NLTK configs. Stemming, digit removal and HTML cleanup make no significant difference.
- **Augmentation barely moves a linear model.** All gains are below 0.6 points. Which 100 reviews you happen to sample matters far more: the standard deviation across subsets is about 3.4 points, versus less than 0.5 points between augmentation settings. Only at 1,000 reviews does EDA give a small gain in all three subsets (+0.55 points on average). Labelling 900 more real reviews adds 10.7 points.
- **Caveats:** one train/test split, 10 comparisons against the base. With a Bonferroni correction (α = 0.005), configs 06, 08 and 09 stay significant; 05 is borderline.

**Lesson:** pre-processing is not "the more, the better". Measure each step on your own task.

## Project structure

```
practical-nlp-ch02-text-preprocessing/
├── src/textprep/            # the package (installed with pip install -e .)
├── tests/                   # pytest tests, run by GitHub Actions
├── configs/                 # one YAML file per pre-processing variant
├── notebooks/               # 01 → 04, run in order
├── results/                 # experiment tables (.md/.json), created by notebooks 03-04
├── figures/                 # plots, created by notebooks 03-04
├── .github/workflows/       # CI: tests on every push and Pull Request
└── pyproject.toml           # package metadata and dependencies
```

## How to run

```bash
git clone https://github.com/AT3060/practical-nlp-ch02-text-preprocessing.git
cd practical-nlp-ch02-text-preprocessing

python -m venv .venv
source .venv/Scripts/activate          # Windows (Git Bash); Linux/macOS: source .venv/bin/activate

pip install -e ".[dev,notebooks]"      # the package + test tools + Jupyter
python -m spacy download en_core_web_sm
python -m spacy download de_core_news_sm   # optional: German examples in notebook 02

pytest                                 # run all tests
jupyter lab                            # then run notebooks 01 → 04
```

NLTK data packages (stop words, WordNet, Punkt, POS tagger) are downloaded automatically on first use. The first notebook downloads the IMDB archive (about 84 MB) and caches it in `data/`, which is not committed.

## What I learned

- **Cleanup is good hygiene, not a magic accuracy boost:** a real HTML parser and Unicode normalization remove artefacts such as `<br />`, but for TF-IDF on IMDB they changed accuracy by less than half a point.
- **There is no universal pre-processing:** steps that are standard in tutorials (stop-word removal, lemmatization) made this sentiment classifier measurably worse; and German umlauts must not be stripped.
- **Measure, don't assume:** extrinsic evaluation with a fixed model and a significance test shows which steps are worth their cost.
- **Engineering practice:** a `src/` layout, `pyproject.toml`, YAML configs, `pytest` with docstring tests, and CI with GitHub Actions.

## Tech stack

Python · NLTK · spaCy · BeautifulSoup · scikit-learn · SciPy · pandas · pytest · GitHub Actions · Jupyter

## Reference

Vajjala, S., Majumder, B., Gupta, A., & Surana, H. (2020). *Practical Natural Language Processing.* O'Reilly Media, Chapter 2.
Maas, A. et al. (2011). *Learning Word Vectors for Sentiment Analysis.* ACL. (IMDB dataset)
Wei, J. & Zou, K. (2019). *EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks.* EMNLP.

The code in this repository is my own implementation; it is not copied from the book.

## License

[MIT](LICENSE)
