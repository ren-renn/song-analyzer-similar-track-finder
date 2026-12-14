import numpy as np
from sklearn.preprocessing import StandardScaler
from sqlalchemy import select

from backend.app.database import SessionLocal
from backend.app.ml_service import FEATURE_NAMES
from backend.app.models import Track, TrackFeature

SELF_MATCH = 0.9999  # similarity this high means the same clip, so skip it

_index = None
_scaler = None


def _build_index():
    global _scaler
    with SessionLocal() as db:
        rows = db.execute(
            select(Track.id, Track.title, Track.genre_label, TrackFeature.feature)
            .join(TrackFeature, TrackFeature.track_id == Track.id)
        ).all()

    ids = [r.id for r in rows]
    titles = [r.title for r in rows]
    genres = [r.genre_label for r in rows]
    X = np.array([[r.feature[name] for name in FEATURE_NAMES] for r in rows])

    _scaler = StandardScaler()
    X = _scaler.fit_transform(X)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = X / norms  # unit length, so a dot product equals cosine similarity
    return ids, titles, genres, X


def get_index():
    global _index
    if _index is None:
        _index = _build_index()
    return _index


def find_similar(track_id: int, k: int = 5):
    ids, titles, genres, X = get_index()
    if track_id not in ids:
        return None

    i = ids.index(track_id)
    sims = X @ X[i]
    sims[i] = -np.inf  # never return the query track itself
    top = np.argsort(-sims)[:k]

    return [
        {
            "track_id": ids[j],
            "title": titles[j],
            "genre": genres[j],
            "similarity": round(float(sims[j]), 3),
        }
        for j in top
    ]


def similar_to_clip(features: dict, k: int = 5):
    """Rank library tracks against an uploaded clip's raw features."""
    ids, titles, genres, X = get_index()
    assert _scaler is not None

    v = np.array([[features[name] for name in FEATURE_NAMES]], dtype=float)
    v = _scaler.transform(v)[0]
    norm = np.linalg.norm(v)
    if norm > 0:
        v = v / norm

    sims = X @ v
    results = []
    for j in np.argsort(-sims):
        if sims[j] >= SELF_MATCH:
            continue
        results.append({
            "track_id": ids[j],
            "title": titles[j],
            "genre": genres[j],
            "similarity": round(float(sims[j]), 3),
        })
        if len(results) == k:
            break
    return results
