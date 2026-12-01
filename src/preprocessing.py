"""
preprocessing.py — Turn cleaned texts into model inputs.
 
Steps (all fitted on TRAIN only):
    1. build_vocab        : word -> integer index (most frequent words, <PAD>=0, <OOV>=1)
    2. texts_to_sequences : "i feel happy" -> [2, 3, 57]
    3. pad_sequences      : fixed length max_len -> [2, 3, 57, 0, 0, ...]
    4. encode_labels      : 1 -> [0, 1, 0, 0, 0, 0]  (one-hot)
    5. get_class_weights  : rare emotions get a bigger weight in the loss
 
Usage:
    from src.preprocessing import build_vocab, texts_to_padded, encode_labels, get_class_weights
"""
import json
from collections import Counter
from pathlib import Path
 
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
 
PAD_TOKEN = "<PAD>"   # index 0: filler for short sequences (ignored by the model with mask_zero)
PAD_INDEX = 0
OOV_INDEX = 1         # index 1: any word not in the vocabulary
 
# Vocabulary

def build_vocab(texts, vocab_size: int, oov_token: str) -> dict[str, int]:
    """Build the vocabulary from TRAIN texts only (prevents data leakage).
 
    Index 0 is reserved for padding and index 1 for unknown words, so the
    vocabulary keeps the (vocab_size - 2) most frequent words.
 
    Args:
        texts: iterable of cleaned texts (train split only).
        vocab_size (int): total size of the vocabulary, including <PAD> and <OOV>.
        oov_token (str): token used for unknown words (e.g. "<OOV>").
 
    Returns:
        dict[str, int]: word -> index.
    """
    
    counts = Counter(word for text in texts for word in text.split())
    most_common = [word for word, _ in counts.most_common(vocab_size - 2)]
    
    vocab = {PAD_TOKEN: PAD_INDEX, oov_token: OOV_INDEX}
    for index, word in enumerate(most_common, start=2):
        vocab[word] = index
    return vocab

def save_vocab(vocab: dict[str, int], path) -> None:
    """Save the vocabulary as JSON (needed by predict.py to encode new texts)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=0)
        
def load_vocab(path) -> dict[str, int]:
    """Load a vocabulary saved with save_vocab."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
    
# Sequences and padding

def texts_to_sequences(texts, vocab: dict[str, str]) -> list[list[int]]:
    """Replace every word by its index; unknown words become OOV_INDEX (1).
 
    Args:
        texts: iterable of cleaned texts.
        vocab (dict): word -> index, from build_vocab.
 
    Returns:
        list[list[int]]: one list of indices per text.
    """
    return [[vocab.get(word,OOV_INDEX) for word in text.split()] for text in texts]

def pad_sequences(sequences, max_len: int, padding: str = "post", truncating: str = "post") -> np.ndarray:
    """Give every sequence the same length max_len.
 
    Short sequences are completed with zeros, long ones are cut.
 
    Args:
        sequences (list[list[int]]): output of texts_to_sequences.
        max_len (int): target length (from config.yaml).
        padding (str): "post" adds zeros at the end, "pre" at the start.
        truncating (str): "post" cuts the end, "pre" cuts the start.
 
    Returns:
        np.ndarray: integer matrix of shape (n_texts, max_len).
    """
    padded = np.full((len(sequences), max_len), PAD_INDEX, dtype=np.int32)
    for i, seq in enumerate(sequences):
        seq = seq[:max_len] if truncating == "post" else seq[-max_len:]
        if padding == "post":
            padded[i, :len(seq)] = seq
        else:
            padded[i, max_len - len(seq):] = seq
    return padded

def texts_to_padded(texts, vocab: dict[str, int], config: dict) -> np.ndarray:
    """Shortcut: texts -> sequences -> padded matrix, using the parameters from config.yaml."""
    prep = config["preprocessing"]
    sequences = texts_to_sequences(texts, vocab)
    return pad_sequences(sequences, prep["max_len"], prep["padding"], prep["truncating"])

def oov_rate(sequences) -> float:
    """Share of words that are unknown (OOV) — measures how well the vocabulary covers a split."""
    total = sum(len(seq) for seq in sequences)
    unknown = sum(seq.count(OOV_INDEX) for seq in sequences)
    
    return unknown / total if total else 0.0

# Labels and class weights

def encode_labels(labels, num_classes: int) -> np.ndarray:
    """One-hot encode the labels: 1 -> [0, 1, 0, 0, 0, 0].
 
    Required by the categorical_crossentropy loss and the softmax output (6 probabilities).
 
    Args:
        labels: integer labels (0..num_classes-1).
        num_classes (int): number of emotions.
 
    Returns:
        np.ndarray: float matrix of shape (n, num_classes).
    """
    return np.eye(num_classes, dtype=np.float32)[np.asarray(labels)]

def get_class_weights(labels, num_classes: int) -> dict[int, float]:
    """Compute 'balanced' class weights from TRAIN labels: weight = n_samples / (n_classes * n_class).
 
    A rare emotion gets a weight > 1, so its errors cost more in the loss and the
    model does not simply ignore it.
 
    Args:
        labels: integer train labels.
        num_classes (int): number of emotions.
 
    Returns:
        dict[int, float]: class id -> weight (format expected by model.fit(class_weight=...)).
    """
    classes = np.arange(num_classes)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=np.asarray(labels))
    return {int(c): float(w) for c, w in zip(classes, weights)}