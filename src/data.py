from __future__ import annotations
import pandas as pd
from pathlib import Path

def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the AI4I 2020 dataset from CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path.resolve()}")
    df = pd.read_csv(path)
    return df
