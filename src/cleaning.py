"""
cleaning.py — Data quality checks and text cleaning rules.
"""
import pandas as pd

def find_conflicting_texts(df: pd.DataFrame) -> pd.Index:
    """Return the texts that appear with more than one distinct label."""
    labels_per_text = df.groupby("text")["label"].nunique()
    return labels_per_text[labels_per_text > 1].index

def quality_report(df: pd.DataFrame, num_classes: int = 6) -> dict:
    """Count every data quality problem in one split (does not modify df).

    Returns:
        dict: number of rows affected by each problem.
    """
    conflicting_texts = find_conflicting_texts(df)

    return {
        "rows": len(df),
        "missing_text": int(df["text"].isna().sum()),
        "empty_text": int((df["text"].str.strip() == "").sum()),
        "label_out_of_range": (~df["label"].between(0, num_classes - 1)).sum(),
        "exact_duplicates": int(df.duplicated(subset=["text", "label"]).sum()),
        "conflicting_rows": int(df["text"].isin(conflicting_texts).sum()),
    }


def remove_invalid_rows(df: pd.DataFrame, num_classes: int = 6) -> pd.DataFrame:
    """Remove missing/empty texts, invalid labels, conflicts and exact duplicates.

    Returns:
        pd.DataFrame: a cleaned copy with a fresh index.
    """
    df = df.copy()
    # drop rows with missing text
    df = df.dropna(subset=["text"])
    # drop rows with empty text
    df = df[df["text"].str.strip() != ""]
    # drop rows with label out of range
    df = df[df["label"].between(0, num_classes - 1)]
    # conflicting labels
    df = df[~df["text"].isin(find_conflicting_texts(df))] 
    # drop exact duplicates, keeping the first
    df = df.drop_duplicates(subset=["text", "label"])
    
    return df.reset_index(drop=True)


def remove_cross_split_overlap(splits: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], int]:
    """Remove from TRAIN any text that also appears in validation or test (prevents leakage).

    Returns:
        tuple: (new splits dict, number of train rows removed)
    """
    eval_texts = set(splits["validation"]["text"]) | set(splits["test"]["text"])
    train = splits["train"]
    # keep only train rows whose text is NOT in eval_texts

    new_train = train[~train["text"].isin(eval_texts)].reset_index(drop=True)
    # TODO 11: compute how many rows were removed
    n_removed = len(train) - len(new_train)
    # TODO 12: return a new dict with the filtered train (validation and test unchanged) + the count
    new_splits = {**splits, "train": new_train}
    
    return new_splits, n_removed
