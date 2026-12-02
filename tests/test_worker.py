import uuid

from app.db.models import TranscriptionJob, JobStatus
from app.db.session import SyncSessionLocal
from app.worker.transcribe_worker import claim_next_job


def make_job(session, status=JobStatus.QUEUED):
    job = TranscriptionJob(
        id=uuid.uuid4(),
        filename="test.wav",
        file_path="data/test_uploads/fake.wav",
        status=status,
    )
    session.add(job)
    session.commit()
    return job


def test_claim_next_job_returns_none_when_queue_empty():
    with SyncSessionLocal() as session:
        job = claim_next_job(session)
        assert job is None


def test_claim_next_job_claims_a_queued_job():
    with SyncSessionLocal() as session:
        created = make_job(session)

    with SyncSessionLocal() as session:
        claimed = claim_next_job(session)
        assert claimed is not None
        assert claimed.id == created.id
        assert claimed.status == JobStatus.PROCESSING
        assert claimed.started_at is not None


def test_claim_next_job_does_not_reclaim_processing_jobs():
    with SyncSessionLocal() as session:
        make_job(session, status=JobStatus.PROCESSING)

    with SyncSessionLocal() as session:
        claimed = claim_next_job(session)
        assert claimed is None


def test_claim_next_job_respects_fifo_order():
    with SyncSessionLocal() as session:
        first = make_job(session)
        second = make_job(session)

    with SyncSessionLocal() as session:
        claimed = claim_next_job(session)
        assert claimed.id == first.id

    with SyncSessionLocal() as session:
        claimed = claim_next_job(session)
        assert claimed.id == second.id
