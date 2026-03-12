# genre-radar

Classifies Project Gutenberg novels as Romance or Non-Romance with 83.75% test accuracy using a TF-IDF + SGD logistic regression pipeline.

## Overview

Genre detection at the full-book level is a noisy multi-class problem due to the range of prose styles spanning centuries of literature. This project trains on ~3,600 plain-text books sourced from Project Gutenberg (1,800 romance, 1,800 non-romance), applies TF-IDF feature extraction with sublinear TF scaling and English stop-word removal, and fits an SGDClassifier with L2 regularisation. The trained model is serialised to disk for single-book inference.

## Tech Stack

- **Python 3** — core language
- `scikit-learn` — `TfidfVectorizer` (10,000 features, unigrams, sublinear TF), `SGDClassifier` (log-loss, L2 penalty, α=1e-4)
- `pandas` — dataset loading and stratified splitting (60/20/20 train/dev/test)
- `pickle` — model serialisation to `model.dat`
- Data: Project Gutenberg plain-text `.txt` files (romance and non-romance sub-directories)

## Project Structure

```
genre-radar/
├── classifier_train.py            # Loads data, trains TF-IDF + SGD model, saves model.dat
├── classify.py                    # Loads model.dat; predicts Romance / Non-Romance for a single file
├── data/
│   ├── romance/                   # ~1,800 romance novel .txt files (Gutenberg IDs as filenames)
│   └── non_romance/               # ~1,800 non-romance novel .txt files
└── download_helpers/
    ├── download_gutenberg_texts.py  # Utility to fetch books by Gutenberg ID
    ├── romance_ids.txt              # List of Gutenberg romance book IDs
    └── non_romance_ids.txt          # List of Gutenberg non-romance book IDs
```

## Usage

```bash
pip install scikit-learn pandas

# Train
python classifier_train.py
# Outputs: model.dat, dev/test accuracy and classification report

# Classify a single book
python classify.py model.dat data/romance/72.txt
```

## Results / Output

Training prints dev and test classification reports (precision, recall, F1 per class). The achieved test accuracy is **83.75%**. `classify.py` prints a single line: `Classification result:  Romance` or `Classification result:  Non-Romance`.
