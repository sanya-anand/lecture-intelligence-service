import io
import uuid

import pytest
from sqlalchemy import select

from app.db.models import TranscriptionJob, TranscriptSegment, JobStatus
from app.db.session import SyncSessionLocal


def make_wav_bytes(duration_seconds: float = 1.0) -> bytes:
    """Minimal valid WAV header + silence, just enough for upload tests
    that don't actually run transcription."""
    import struct
    sample_rate = 16000
    num_samples = int(sample_rate * duration_seconds)
    data = b"\x00\x00" * num_samples

    header = b"RIFF"
    header += struct.pack("<I", 36 + len(data))
    header += b"WAVEfmt "
    header += struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
    header += b"data"
    header += struct.pack("<I", len(data))
    return header + data


@pytest.mark.anyio
async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_upload_rejects_bad_extension(client):
    resp = await client.post(
        "/api/upload",
        files={"file": ("notaudio.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400


@pytest.mark.anyio
async def test_upload_accepts_wav_and_creates_job(client):
    wav_bytes = make_wav_bytes()
    resp = await client.post(
        "/api/upload",
        files={"file": ("test.wav", wav_bytes, "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "job_id" in body
    assert body["status"] == "queued"

    # confirm it actually landed in the DB
    job_id = uuid.UUID(body["job_id"])
    with SyncSessionLocal() as session:
        job = session.get(TranscriptionJob, job_id)
        assert job is not None
        assert job.status == JobStatus.QUEUED
        assert job.filename == "test.wav"


@pytest.mark.anyio
async def test_status_for_unknown_job_returns_404(client):
    fake_id = uuid.uuid4()
    resp = await client.get(f"/api/status/{fake_id}")
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_transcript_for_incomplete_job_returns_409(client):
    wav_bytes = make_wav_bytes()
    upload_resp = await client.post(
        "/api/upload",
        files={"file": ("test2.wav", wav_bytes, "audio/wav")},
    )
    job_id = upload_resp.json()["job_id"]

    resp = await client.get(f"/api/transcript/{job_id}")
    assert resp.status_code == 409


@pytest.mark.anyio
async def test_transcript_and_search_after_manual_completion(client):
    """Simulate a worker completing a job, without running real
    transcription, then verify the read endpoints work correctly."""
    wav_bytes = make_wav_bytes()
    upload_resp = await client.post(
        "/api/upload",
        files={"file": ("test3.wav", wav_bytes, "audio/wav")},
    )
    job_id = uuid.UUID(upload_resp.json()["job_id"])

    with SyncSessionLocal() as session:
        job = session.get(TranscriptionJob, job_id)
        job.status = JobStatus.DONE
        job.duration_seconds = 1.0
        session.add(TranscriptSegment(
            job_id=job_id, start_time=0.0, end_time=1.0, text="unique marker phrase"
        ))
        session.commit()

    resp = await client.get(f"/api/transcript/{job_id}")
    assert resp.status_code == 200
    segments = resp.json()["segments"]
    assert len(segments) == 1
    assert segments[0]["text"] == "unique marker phrase"

    search_resp = await client.get("/api/search", params={"q": "marker"})
    assert search_resp.status_code == 200
    results = search_resp.json()["results"]
    assert any(r["text"] == "unique marker phrase" for r in results)
