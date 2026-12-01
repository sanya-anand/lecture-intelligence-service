import os
import uuid
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.models import TranscriptionJob, TranscriptSegment, JobStatus
from app.db.session import get_async_session

router = APIRouter()

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}


@router.post("/upload")
async def upload_audio(
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_async_session),
):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    os.makedirs(settings.upload_dir, exist_ok=True)
    job_id = uuid.uuid4()
    dest_path = os.path.join(settings.upload_dir, f"{job_id}{ext}")

    size = 0
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    with open(dest_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                f.close()
                os.remove(dest_path)
                raise HTTPException(413, "File too large")
            f.write(chunk)

    job = TranscriptionJob(
        id=job_id,
        filename=file.filename,
        file_path=dest_path,
        status=JobStatus.QUEUED,
    )
    session.add(job)
    await session.commit()

    return {"job_id": str(job_id), "status": "queued"}


@router.get("/status/{job_id}")
async def get_status(job_id: uuid.UUID, session: AsyncSession = Depends(get_async_session)):
    job = await session.get(TranscriptionJob, job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return {
        "job_id": str(job.id),
        "status": job.status,
        "filename": job.filename,
        "duration_seconds": job.duration_seconds,
        "error_message": job.error_message,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
    }


@router.get("/transcript/{job_id}")
async def get_transcript(job_id: uuid.UUID, session: AsyncSession = Depends(get_async_session)):
    job = await session.get(TranscriptionJob, job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job.status != JobStatus.DONE:
        raise HTTPException(409, f"Job is {job.status}, not done yet")

    result = await session.execute(
        select(TranscriptSegment)
        .where(TranscriptSegment.job_id == job_id)
        .order_by(TranscriptSegment.start_time)
    )
    segments = result.scalars().all()
    return {
        "job_id": str(job_id),
        "segments": [
            {"start": s.start_time, "end": s.end_time, "text": s.text}
            for s in segments
        ],
    }


@router.get("/search")
async def search_transcripts(q: str, session: AsyncSession = Depends(get_async_session)):
    result = await session.execute(
        select(TranscriptSegment, TranscriptionJob.filename)
        .join(TranscriptionJob, TranscriptSegment.job_id == TranscriptionJob.id)
        .where(TranscriptSegment.text.ilike(f"%{q}%"))
        .order_by(TranscriptSegment.job_id, TranscriptSegment.start_time)
        .limit(100)
    )
    rows = result.all()
    return {
        "query": q,
        "results": [
            {
                "job_id": str(seg.job_id),
                "filename": filename,
                "start": seg.start_time,
                "end": seg.end_time,
                "text": seg.text,
            }
            for seg, filename in rows
        ],
    }
