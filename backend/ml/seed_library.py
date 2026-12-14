import hashlib
from pathlib import Path

import pandas as pd
from sqlalchemy import select

from backend.app.database import SessionLocal
from backend.app.models import Track, TrackFeature

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data" / "features.csv"
AUDIO_DIR = ROOT / "data" / "genres_original"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    df = pd.read_csv(FEATURES)
    feature_cols = [c for c in df.columns if c not in ("file", "genre")]
    added = skipped = 0

    with SessionLocal() as db:
        for row in df.to_dict("records"):
            audio_path = AUDIO_DIR / row["genre"] / row["file"]
            file_hash = file_sha256(audio_path)

            if db.scalar(select(Track.id).where(Track.file_hash == file_hash)):
                skipped += 1
                continue

            track = Track(
                title=Path(row["file"]).stem,
                genre_label=row["genre"],
                duration_seconds=30.0,
                source="gtzan",
                file_hash=file_hash,
            )
            track.features = TrackFeature(
                feature={c: float(row[c]) for c in feature_cols}
            )
            db.add(track)
            added += 1

        db.commit()

    print(f"Added {added} tracks, skipped {skipped} already in the library")


if __name__ == "__main__":
    main()
