from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)
CLIP = "data/genres_original/blues/blues.00000.wav"


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_analyze_returns_genre_and_similar_tracks():
    with open(CLIP, "rb") as f:
        res = client.post("/api/analyze", files={"file": ("blues.wav", f, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["genre"] in {
        "blues",
        "classical",
        "country",
        "disco",
        "hiphop",
        "jazz",
        "metal",
        "pop",
        "reggae",
        "rock",
    }
    assert 0 <= body["confidence"] <= 1
    assert len(body["similar"]) == 5


def test_analyze_rejects_non_wav():
    res = client.post(
        "/api/analyze", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert res.status_code == 400


def test_analyze_rejects_corrupt_wav():
    res = client.post(
        "/api/analyze", files={"file": ("bad.wav", b"not audio", "audio/wav")}
    )
    assert res.status_code == 422

