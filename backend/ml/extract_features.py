"""Extract fixed-length audio features from GTZAN clips into a CSV."""

import csv
import sys
from pathlib import Path

import librosa
import numpy as np

SR = 22050  # sample rate; librosa resamples every clip to this
DURATION = 30  # seconds analyzed per clip
N_MFCC = 20  # number of MFCC coefficients

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "genres_original"
OUTPUT = ROOT / "data" / "features.csv"


def extract(path):
    """Return a flat dict of summary statistics for one audio file."""
    y, sr = librosa.load(path, sr=SR, duration=DURATION)
    if y.size == 0:
        raise ValueError("empty audio")

    tracks = {
        "mfcc": librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC),
        "centroid": librosa.feature.spectral_centroid(y=y, sr=sr),
        "rolloff": librosa.feature.spectral_rolloff(y=y, sr=sr),
        "zcr": librosa.feature.zero_crossing_rate(y),
        "chroma": librosa.feature.chroma_stft(y=y, sr=sr),
    }

    row = {}
    for name, arr in tracks.items():
        for i, (mean, var) in enumerate(zip(arr.mean(axis=1), arr.var(axis=1))):
            row[f"{name}_{i}_mean"] = float(mean)
            row[f"{name}_{i}_var"] = float(var)

    tempo = librosa.feature.tempo(y=y, sr=sr)
    row["tempo"] = float(np.atleast_1d(tempo)[0])
    return row


def main():
    input_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_INPUT
    files = sorted(input_dir.glob("*/*.wav"))
    print(f"Found {len(files)} files in {input_dir}")

    rows, failed = [], []
    for i, path in enumerate(files, 1):
        try:
            features = extract(path)
        except (ValueError, RuntimeError, EOFError, OSError) as exc:
            # unreadable or corrupt audio; skip it and keep going
            failed.append((path.name, str(exc)))
            continue
        rows.append({"file": path.name, "genre": path.parent.name, **features})
        if i % 100 == 0:
            print(f"  processed {i}/{len(files)}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {OUTPUT}")
    if failed:
        print(f"Skipped {len(failed)} unreadable files:")
        for name, reason in failed:
            print(f"  {name}: {reason}")


if __name__ == "__main__":
    main()
