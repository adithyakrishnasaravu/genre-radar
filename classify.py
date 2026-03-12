"""Classifies a novel as Romance or Non-Romance using a pre-trained TF-IDF + SGD model.

Model details:
    Training set: 1800 romance + 1800 non-romance texts sourced from Project Gutenberg.
    Split: 60% train, 20% dev, 20% test. Vectorized with TF-IDF, trained with SGDClassifier.
    Test Accuracy: 0.8375
"""

import sys
import pickle
import os


def load_model(model_path):
    """Load a pickled (vectorizer, classifier) pair from disk.

    Args:
        model_path: Path to the .dat file produced by classifier_train.py.

    Returns:
        Tuple of (vectorizer, classifier).
    """
    with open(model_path, 'rb') as file:
        vectorizer, classifier = pickle.load(file)
    return vectorizer, classifier


def load_text(file_path):
    """Read and return the full text content of a file.

    Args:
        file_path: Path to the text file.

    Returns:
        File contents as a string.
    """
    with open(file_path, 'r', encoding='utf-8') as file:
        text = file.read()
    return text


def classify(text, model, vectorizer):
    """Predict whether a text belongs to the Romance or Non-Romance genre.

    Args:
        text: Raw text string to classify.
        model: Trained SGDClassifier instance.
        vectorizer: Fitted TfidfVectorizer instance.

    Returns:
        'Romance' or 'Non-Romance' label string.
    """
    X = vectorizer.transform([text])
    prediction = model.predict(X)[0]
    label = "Romance" if prediction == 1 else "Non-Romance"
    return label


if __name__ == "__main__":

    if len(sys.argv) != 3:
        print("Usage: python classify.py <model_path> <text_path>")
        sys.exit(1)

    model_name, test_doc = sys.argv[1], sys.argv[2]

    if not os.path.exists(model_name):
        print(f"Model not found: {model_name}")
        sys.exit(1)

    if not os.path.exists(test_doc):
        print(f"Test document not found: {test_doc}")
        sys.exit(1)

    vectorizer, model = load_model(model_name)
    text = load_text(test_doc)

    label = classify(text, model, vectorizer)
    print(f"\nClassification result:  {label}\n")
