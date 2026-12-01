"""
models.py — Model definitions: TF-IDF + Logistic Regression baseline (SimpleRNN / LSTM added in Sprint 2).
 
Usage:
    from src.models import build_baseline
    baseline = build_baseline(config)
    baseline.fit(train_texts, train_labels)
"""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Baseline: TF-IDF + Logistic Regression 

def build_baseline(config: dict) -> Pipeline:
    """Build the TF-IDF + Logistic Regression pipeline from config.yaml.
 
    A Pipeline chains the two steps, so that:
      - fit() learns the TF-IDF vocabulary AND the classifier on the SAME (train) data,
      - predict() applies exactly the same transformation to new texts.
    This makes data leakage impossible: TF-IDF is never fitted on validation/test.
 
    Args:
        config (dict): project configuration.
 
    Returns:
        Pipeline: an unfitted sklearn pipeline (tfidf -> logreg).
    """
    params = config["baseline"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=params["max_features"],
            ngram_range=tuple(params["ngram_range"]), # (1, 2): words + pairs of words ("not happy")
        )),
        ("logreg", LogisticRegression(
            class_weight=params["class_weight"],
            max_iter=params["max_iter"],
            random_state=config["seed"],
        )),
    ])

def save_baseline(model: Pipeline, path) -> None:
    """Save the fitted baseline pipeline with joblib (the standard format for sklearn models)."""
    joblib.dump(model, path)
    
def load_baseline(path) -> Pipeline:
    """Load a baseline pipeline saved with save_baseline."""
    return joblib.load(path)