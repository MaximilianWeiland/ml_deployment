import os
import joblib
import pandas as pd

from src.data.preprocess import preprocess_data
from src.features.build_features import build_features

_ARTIFACTS = os.path.join(os.path.dirname(__file__), "..", "..", "artifacts")

model = joblib.load(os.path.join(_ARTIFACTS, "model.pkl"))
preprocessing = joblib.load(os.path.join(_ARTIFACTS, "preprocessing.pkl"))
FEATURE_COLS = preprocessing["feature_columns"]
THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.4"))


def _serve_transform(df: pd.DataFrame) -> pd.DataFrame:
    df = preprocess_data(df)
    df = build_features(df)
    return df.reindex(columns=FEATURE_COLS, fill_value=0)


def predict(input_dict: dict) -> str:
    df = pd.DataFrame([input_dict])
    df_enc = _serve_transform(df)
    proba = model.predict_proba(df_enc)[:, 1]
    result = int(proba[0] >= THRESHOLD)
    return "Likely to churn" if result == 1 else "Not likely to churn"
