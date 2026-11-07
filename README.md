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

<!-- Paste the tables from results/preprocessing_experiment.md and results/augmentation.md here after running notebooks 03 and 04 -->

*Run notebooks 03 and 04 to fill in this section (see "How to run").*

### Key findings
<!-- 3–5 bullet points in your own words, based on your results -->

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

- **Cleanup first:** a real HTML parser and Unicode normalization remove artefacts that would otherwise become features.
- **There is no universal pre-processing:** NLTK's stop-word list contains negations, which matter for sentiment; and German umlauts must not be stripped.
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
