import tempfile
from pathlib import Path

import joblib
import pandas as pd

from backend.ml.extract_features import extract

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "backend" / "ml" / "artifacts" / "genre_model.joblib"

_bundle = joblib.load(MODEL_PATH)
MODEL = _bundle["pipeline"]
FEATURE_NAMES = _bundle["feature_names"]
LABELS = _bundle["labels"]
MODEL_VERSION = "svm_rbf-v1"


def predict_genre(data: bytes):
    """Return (genre, confidence, features) for the raw bytes of a WAV file."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        features = extract(path)
    finally:
        Path(path).unlink(missing_ok=True)

    X = pd.DataFrame([features])[FEATURE_NAMES]
    probs = MODEL.predict_proba(X)[0]
    best = int(probs.argmax())
    return LABELS[best], float(probs[best]), features
