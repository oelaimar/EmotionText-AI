"""
data_loader.py — Load the dair-ai/emotion dataset and save a raw copy.

Usage:
    from src.data_loader import load_emotion_dataset
    splits = load_emotion_dataset(config)   # {"train": df, "validation": df, "test": df}
"""
import pandas as pd
from datasets import load_dataset

from src.config import PROJECT_ROOT

SPLITS = ["train", "validation", "test"]


def download_dataset(config: dict) -> dict[str, pd.DataFrame]:
    """Download the dataset from Hugging Face and return one DataFrame per split.

    Args:
        config (dict): project configuration.

    Returns:
        dict[str, pd.DataFrame]: {"train": ..., "validation": ..., "test": ...}
    """
    ds = load_dataset(config["data"]["dataset_name"], "split")
    assert ds["train"].features["label"].names == config["data"]["labels"], \
        "Label names in config.yaml don't match the dataset"
    return {name: ds[name].to_pandas() for name in SPLITS}

def add_emotion_column(df: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Add an 'emotion' column with the emotion name for each label id.

    Args:
        df (pd.DataFrame): DataFrame with a 'label' column (0..5).
        labels (list[str]): emotion names, index = label id.

    Returns:
        pd.DataFrame: a copy of df with the new 'emotion' column.
    """
    df = df.copy()
    id_to_emotion = {i: name for i, name in enumerate(labels)}
    df["emotion"] = df["label"].map(id_to_emotion)        
    return df


def save_raw(splits, config):
    """Save each split as a CSV in data/raw/ (raw copy, never modified afterwards)."""
    raw_dir = PROJECT_ROOT / config["data"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(raw_dir / f"{name}.csv", index=False)


def load_emotion_dataset(config: dict, force_download: bool=False) -> dict[str, pd.DataFrame]:
    """Main entry point: load the 3 splits, from data/raw/ if available, else from Hugging Face.

    Args:
        config (dict): project configuration.
        force_download (bool): re-download even if the raw CSVs exist.

    Returns:
        dict[str, pd.DataFrame]: the 3 splits, each with an 'emotion' column.
    """
    raw_dir = PROJECT_ROOT / config["data"]["raw_dir"]
    raw_files_exist = all((raw_dir / f"{s}.csv").exists() for s in SPLITS)

    if raw_files_exist and not force_download:
        splits = {
            s: pd.read_csv(raw_dir / f"{s}.csv", keep_default_na=False)
            for s in SPLITS
        }
    else:
        splits = download_dataset(config)
        save_raw(splits, config)

    labels = config["data"]["labels"]
    return {name: add_emotion_column(df, labels) for name, df in splits.items()}

def save_processed(splits: dict[str, pd.DataFrame], config: dict) -> None:
    """Save each cleaned split as a CSV in data/processed/."""
    
    processed_dir = PROJECT_ROOT / config["data"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(processed_dir / f"{name}.csv", index=False)
        
def load_processed(config: dict) -> dict[str, pd.DataFrame]:
    """Load the cleaned splits saved in data/processed/ by notebook 01."""
    processed_dir = PROJECT_ROOT / config["data"]["processed_dir"]
    return {
        s: pd.read_csv(processed_dir / f"{s}.csv", keep_default_na=False)
        for s in SPLITS
    }