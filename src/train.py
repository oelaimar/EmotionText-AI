def get_callbacks(config: dict, checkpoint_path) -> list:
    """Callbacks used during training"""
    from tensorflow import keras
    
    t = config["training"]
    return [
        keras.callbacks.EarlyStopping(
            monitor=t["monitor"], patience=t["early_stopping_patience"], restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path), monitor=t["monitor"], save_best_only=True
        ),
    ]
    
def train_model(model, name, X_train, y_train, X_val, y_val, class_weights, config: dict , model_dir):
    """Train one model with validation, class weights and callbacks; return (history, duration)."""
    import time
    checkpoint = model_dir / f"{name}_best.keras"
    start = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config["training"]["epochs"],
        batch_size=config["training"]["batch_size"],
        class_weight=class_weights,
        callbacks=get_callbacks(config, checkpoint),
        verbose=1,
    )
    duration = time.time() - start
    print(f"\n{name}: {len(history.history['loss'])} epochs in {duration:.0f} s — best model saved to {checkpoint.name}")
    return history.history, duration


def run_experiment(section, key, value, config, X_train, y_train, vocab, X_val, y_val, class_weights, model_dir, y_val_int):
    """Train an LSTM with ONE parameter changed; return its validation metrics."""
    import copy
    from src.config import set_seed
    from src.evaluate import compute_metrics
    import time
    
    cfg = copy.deepcopy(config)
    cfg[section][key] = value
    set_seed(cfg["seed"])
    model = build_rnn_model("lstm", cfg, vocab_size=len(vocab))
    start = time.time()
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=cfg["training"]["epochs"], batch_size=cfg["training"]["batch_size"],
        class_weight=class_weights,
        callbacks=get_callbacks(cfg, model_dir / f"exp_lstm_{key}_{value}.keras"),
        verbose=0,
    )
    metrics = compute_metrics(y_val_int, model.predict(X_val, verbose=0).argmax(axis=1))
    metrics.update({"train_time_s": round(time.time() - start, 1), "epochs_run": len(history.history["loss"])})
    return metrics
