"""
models.py — Model definitions:
    - TF-IDF + Logistic Regression baseline (scikit-learn)
    - SimpleRNN and LSTM sharing the same architecture (Keras)
Usage:
    from src.models import build_baseline, build_rnn_model, get_callbacks
    baseline = build_baseline(config)
    lstm = build_rnn_model("lstm", config, vocab_size=len(vocab))
"""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Baseline: TF-IDF + Logistic Regression 

def build_baseline(config: dict) -> Pipeline:
    """Build the TF-IDF + Logistic Regression pipeline from config.yaml."""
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

# Recurrent models: SimpleRNN and LSTM 

def build_rnn_model(cell: str, config: dict, vocab_size: int):
    """Build and compile a recurrent classifier with the shared architecture."""
    from tensorflow import keras
    from tensorflow.keras import layers
    
    m, t = config["model"], config["training"]
    recurrent_layers = {"simplernn": layers.SimpleRNN, "lstm": layers.LSTM}
    if cell not in recurrent_layers:
        raise ValueError(f"cell must be one of {list(recurrent_layers)}, got {cell!r}")
    
    model = keras.Sequential(
        [
            keras.Input(shape=(config["preprocessing"]["max_len"],), dtype="int32"),
            layers.Embedding(input_dim=vocab_size, output_dim=m["embedding_dim"], mask_zero=True),
            recurrent_layers[cell](m["rnn_units"]),
            layers.Dropout(m["dropout"]),
            layers.Dense(m["num_classes"], activation="softmax"),
        ],
        name=cell,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=t["learning_rate"]),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    
    return model

