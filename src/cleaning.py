"""
cleaning.py — Data quality checks and text cleaning rules.
"""
import pandas as pd
import re

# Compiled once at import time (faster when cleaning 16,000 texts)
URL_PATTERN = re.compile(r"http\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
NON_LETTER_PATTERN = re.compile(r"[^a-z\s]")
SPACES_PATTERN = re.compile(r"\s+")

def find_conflicting_texts(df: pd.DataFrame, text_col: str = "text") -> pd.Index:
    """Return the texts that appear with more than one distinct label."""
    labels_per_text = df.groupby(text_col)["label"].nunique()
    return labels_per_text[labels_per_text > 1].index

def quality_report(df: pd.DataFrame, num_classes: int = 6, text_col: str = "text") -> dict:
    """Count every data quality problem in one split (does not modify df).

    Returns:
        dict: number of rows affected by each problem.
    """
    conflicting_texts = find_conflicting_texts(df)

    return {
        "rows": len(df),
        "missing_text": int(df[text_col].isna().sum()),
        "empty_text": int((df[text_col].str.strip() == "").sum()),
        "label_out_of_range": (~df["label"].between(0, num_classes - 1)).sum(),
        "exact_duplicates": int(df.duplicated(subset=[text_col, "label"]).sum()),
        "conflicting_rows": int(df[text_col].isin(conflicting_texts).sum()),
    }

def remove_invalid_rows(df: pd.DataFrame, num_classes: int = 6, text_col: str = "text") -> pd.DataFrame:
    """Remove missing/empty texts, invalid labels, conflicts and exact duplicates.

    Returns:
        pd.DataFrame: a cleaned copy with a fresh index.
    """
    df = df.copy()
    # drop rows with missing text
    df = df.dropna(subset=[text_col])
    # drop rows with empty text
    df = df[df[text_col].str.strip() != ""]
    # drop rows with label out of range
    df = df[df["label"].between(0, num_classes - 1)]
    # conflicting labels
    df = df[~df[text_col].isin(find_conflicting_texts(df))] 
    # drop exact duplicates, keeping the first
    df = df.drop_duplicates(subset=[text_col, "label"])
    
    return df.reset_index(drop=True)

def remove_cross_split_overlap(splits: dict[str, pd.DataFrame], text_col: str = "text") -> tuple[dict[str, pd.DataFrame], int]:
    """Remove from TRAIN any text that also appears in validation or test (prevents leakage).

    Returns:
        tuple: (new splits dict, number of train rows removed)
    """
    eval_texts = set(splits["validation"][text_col]) | set(splits["test"][text_col])
    train = splits["train"]
    # keep only train rows whose text is NOT in eval_texts
    new_train = train[~train[text_col].isin(eval_texts)].reset_index(drop=True)
    # compute how many rows were removed
    n_removed = len(train) - len(new_train)
    # filtered train (validation and test unchanged) + the count
    new_splits = {**splits, "train": new_train}
    
    return new_splits, n_removed

def clean_text(text) -> str:
    """Clean one message: lowercase → URLs & mentions → punctuation & digits → spaces.

    Args:
        text: the raw message (anything that is not a string returns "").

    Returns:
        str: the cleaned message.
    """
    
    # None, NaN, numbers → empty text
    if not isinstance(text, str):        
        return ""
    
    # lowercase
    text = text.lower()
    # remove URLs
    text = URL_PATTERN.sub(" ",  text)
    # remove mentions
    text = MENTION_PATTERN.sub(" ", text)
    # remove everything that is not a letter or a space
    text = NON_LETTER_PATTERN.sub(" ", text)
    # replace runs of spaces by ONE space, then .strip() the ends
    text = " ".join(text.split()).strip()
    
    return text

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with a new 'clean_text' column (original 'text' kept for comparison)."""
    df = df.copy()
    # apply clean_text to every message
    df["clean_text"] = df["text"].apply(clean_text)
    return df
