"""
evaluate.py — Metrics, classification report and confusion matrix (shared by all models).
 
Usage:
    from src.evaluate import compute_metrics, classification_report_df, plot_confusion_matrix
"""

import json
from pathlib import Path
 
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

def compute_metrics(y_true, y_pred) -> dict:
    """Compute the main metrics for a multi-class classifier.
 
    - accuracy: share of correct predictions (can look good even if rare classes are ignored)
    - macro precision / recall / F1: average over the 6 emotions, each emotion counts EQUALLY
      -> the fairest summary when classes are imbalanced
    - weighted F1: average weighted by class size
 
    Args:
        y_true: true labels (integers).
        y_pred: predicted labels (integers).
 
    Returns:
        dict: metric name -> value (rounded to 4 decimals).
    """
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_macro": round(precision, 4),
        "recall_macro": round(recall, 4),
        "f1_macro": round(f1, 4),
        "f1_weighted": round(f1_weighted, 4),
    }
    
    
def classification_report_df(y_true, y_pred, labels: list[str]) -> pd.DataFrame:
    """Per-emotion precision, recall, F1 and support, as a DataFrame.
 
    Args:
        y_true, y_pred: true and predicted labels (integers).
        labels (list[str]): emotion names, index = label id.
 
    Returns:
        pd.DataFrame: one row per emotion + accuracy / macro / weighted averages.
    """
    raport = classification_report(
        y_true, y_pred, labels=list(range(len(labels))), target_names=labels,
        output_dict=True, zero_division=0,
    )
    
    return pd.DataFrame(raport).T.round(3)

def plot_confusion_matrix(y_true, y_pred, labels: list[str], title: str,
                          normalize: bool = True, save_path=None):
    """Plot the confusion matrix (rows = true emotion, columns = predicted emotion).
 
    With normalize=True each row sums to 1, so the diagonal is the recall of each emotion
    and off-diagonal cells show which emotions are confused with which — readable even
    when classes have very different sizes.
 
    Args:
        y_true, y_pred: true and predicted labels (integers).
        labels (list[str]): emotion names.
        title (str): figure title.
        normalize (bool): show proportions per true class instead of raw counts.
        save_path: optional path to save the figure as PNG.
 
    Returns:
        pd.DataFrame: the (normalised) confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))),
                          normalize="true" if normalize else None)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_df, annot=True, fmt=".2f" if normalize else "d", cmap="Blues",
                cbar=False, ax=ax)
    ax.set(title=title, xlabel="Predicted emotion", ylabel="True emotion")
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    return cm_df

def save_metrics(metrics: dict, path) -> None:
    """Save a metrics dict as JSON (reused in the final comparison table, notebook 06)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
