from pathlib import Path

import pytest

from backend.ml.extract_features import extract

CLIP = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "genres_original"
    / "blues"
    / "blues.00000.wav"
)


@pytest.mark.skipif(not CLIP.exists(), reason="GTZAN audio not available")
def test_extract_returns_71_numeric_features():
    features = extract(CLIP)
    assert len(features) == 71
    assert all(isinstance(v, float) for v in features.values())


@pytest.mark.skipif(not CLIP.exists(), reason="GTZAN audio not available")
def test_extract_is_deterministic():
    first = extract(CLIP)
    second = extract(CLIP)
    assert first.keys() == second.keys()
    for key in first:
        assert first[key] == pytest.approx(second[key])


def test_extract_rejects_non_audio(tmp_path):
    bad = tmp_path / "fake.wav"
    bad.write_bytes(b"this is not audio")
    with pytest.raises((ValueError, RuntimeError, OSError)):
        extract(bad)
