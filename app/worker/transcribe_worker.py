import sys
import time
import traceback
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy import text
from faster_whisper import WhisperModel

from app.core.config import settings
from app.db.models import TranscriptionJob, TranscriptSegment, JobStatus
from app.db.session import SyncSessionLocal

POLL_INTERVAL_SECONDS = 2


def claim_next_job(session) -> TranscriptionJob | None:
    """Atomically claim one queued job using SKIP LOCKED so multiple
    worker processes can run concurrently without double-processing."""
    row = session.execute(
        text("""
            SELECT id FROM transcription_jobs
            WHERE status = 'queued'
            ORDER BY created_at
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        """)
    ).first()

    if row is None:
        return None

    job_id = row[0]
    job = session.get(TranscriptionJob, job_id)
    job.status = JobStatus.PROCESSING
    job.started_at = datetime.now(timezone.utc)
    session.commit()
    return job


def process_job(model: WhisperModel, job: TranscriptionJob):
    session = SyncSessionLocal()
    try:
        segments, info = model.transcribe(job.file_path, vad_filter=True)

        job = session.get(TranscriptionJob, job.id)
        for seg in segments:
            session.add(TranscriptSegment(
                job_id=job.id,
                start_time=seg.start,
                end_time=seg.end,
                text=seg.text.strip(),
            ))

        job.status = JobStatus.DONE
        job.duration_seconds = info.duration
        job.completed_at = datetime.now(timezone.utc)
        session.commit()
        print(f"[worker] Job {job.id} done ({info.duration:.1f}s audio)")

    except Exception as e:
        session.rollback()
        job = session.get(TranscriptionJob, job.id)
        job.status = JobStatus.FAILED
        job.error_message = f"{e}\n{traceback.format_exc()}"[:2000]
        job.completed_at = datetime.now(timezone.utc)
        session.commit()
        print(f"[worker] Job {job.id} FAILED: {e}")
    finally:
        session.close()


def main():
    print(f"[worker] Loading faster-whisper '{settings.whisper_model}' "
          f"on {settings.whisper_device} ({settings.whisper_compute_type}) …")
    model = WhisperModel(
        settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )
    print("[worker] Ready. Polling for jobs …")

    while True:
        session = SyncSessionLocal()
        try:
            job = claim_next_job(session)
        finally:
            session.close()

        if job is None:
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        print(f"[worker] Claimed job {job.id} ({job.filename})")
        process_job(model, job)


if __name__ == "__main__":
    main()
