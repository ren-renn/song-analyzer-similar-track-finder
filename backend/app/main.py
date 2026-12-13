from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile

from backend.app.database import SessionLocal
from backend.app.ml_service import MODEL_VERSION, predict_genre
from backend.app.models import Prediction

app = FastAPI(title="Song Analyzer API")

MAX_BYTES = 10 * 1024 * 1024


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(file: Annotated[UploadFile, File()]):
    if not file.filename or not file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only WAV files are supported for now.")

    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 10 MB.")

    try:
        genre, confidence = predict_genre(data)
    except (ValueError, RuntimeError, EOFError, OSError):
        raise HTTPException(status_code=422, detail="Could not read this audio file.")

    with SessionLocal() as db:
        db.add(Prediction(genre=genre, confidence=confidence, model_version=MODEL_VERSION))
        db.commit()

    return {"genre": genre, "confidence": round(confidence, 3)}
