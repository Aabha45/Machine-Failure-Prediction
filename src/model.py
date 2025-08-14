from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from joblib import dump, load

from .constants import TARGET_COL, DROP_COLS, CAT_COLS, NUM_COLS

@dataclass
class TrainResult:
    pipeline: Pipeline
    metrics: Dict[str, Any]
    feature_importances_: pd.DataFrame

def build_pipeline() -> Pipeline:
    # For wide compatibility across sklearn versions, use 'sparse=False'
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ],
        remainder="passthrough",
    )
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    pipe = Pipeline([("prep", pre), ("clf", clf)])
    return pipe

def split_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=DROP_COLS + [TARGET_COL], errors="ignore")
    y = df[TARGET_COL].astype(int)
    return X, y

def train_evaluate(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42,
                   n_estimators: int = 300, max_depth: int | None = None) -> TrainResult:
    X, y = split_xy(df)
    pipe = build_pipeline()
    # Update hyperparameters
    pipe.named_steps["clf"].set_params(n_estimators=n_estimators, max_depth=max_depth)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "report": classification_report(y_test, preds, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "positives_rate": float(y.mean()),
        "test_size": float(test_size),
    }

    # Map feature importances to names
    pre = pipe.named_steps["prep"]
    ohe = pre.named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CAT_COLS))
    feat_names = cat_names + NUM_COLS
    importances = pipe.named_steps["clf"].feature_importances_
    fi = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values("importance", ascending=False)
    return TrainResult(pipeline=pipe, metrics=metrics, feature_importances_=fi)

def save_model(pipeline: Pipeline, path: str) -> str:
    dump(pipeline, path)
    return path

def load_model(path: str) -> Pipeline:
    return load(path)

def predict_proba(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return pipeline.predict_proba(X)[:, 1]
 