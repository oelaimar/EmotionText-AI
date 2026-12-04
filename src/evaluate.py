"""
evaluate.py — Metrics, classification report and confusion matrix (shared by all models).
 
Usage:
    from src.evaluate import compute_metrics, classification_report_df, plot_confusion_matrix
"""

import json
from pathlib import Path
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

def compute_metrics(y_true, y_pred) -> dict:
    """Compute the main metrics for a multi-class classifier."""
    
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
    """Per-emotion precision, recall, F1 and support, as a DataFrame."""
    raport = classification_report(
        y_true, y_pred, labels=list(range(len(labels))), target_names=labels,
        output_dict=True, zero_division=0,
    )
    
    return pd.DataFrame(raport).T.round(3)

def plot_confusion_matrix(y_true, y_pred, labels: list[str], title: str,
                          normalize: bool = True, save_path=None):
    """Plot the confusion matrix (rows = true emotion, columns = predicted emotion)."""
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
    """Save a metrics dict as JSON"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

def plot_history(history: dict, title: str, save_path=None):
    """Plot training vs validation loss and accuracy, epoch by epoch"""
    epochs = range(1, len(history["loss"]) + 1)
    best_epoch = int(min(range(len(history["val_loss"])), key=history["val_loss"].__getitem__)) + 1
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(epochs, history[metric], marker="o", label=f"train {metric}")
        ax.plot(epochs, history[f"val_{metric}"], marker="o", label=f"validation {metric}")
        ax.axvline(best_epoch, color="grey", linestyle="--", label=f"best epoch ({best_epoch})")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize(), title=f"{title} — {metric}")
        ax.legend()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    
def evaluate_on_validation(model, history, duration, X_val, y_val_int):
    """Validation metrics + training info for one model."""
    y_pred = model.predict(X_val, verbose=0).argmax(axis=1)
    metrics = compute_metrics(y_val_int, y_pred)
    metrics.update({
        "train_time_s": round(duration, 1),
        "epochs_run": len(history["loss"]),
        "best_epoch": int(np.argmin(history["val_loss"])) + 1,
        "n_params": model.count_params(),
    })
    return metrics