import os
import random
from pathlib import Path

import numpy as np
import yaml

# Project root = parent of the src/ folder (works from notebooks AND scripts)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config(path: Path=CONFIG_PATH) -> dict:
    """Read the YAML configuration file and return it as a dictionary."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        if config is None:
            raise ValueError("The configuration file is empty.")
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {path}")

def set_seed(seed: int=42) -> None:
    """Fix all random generators so results are reproducible."""
    
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)