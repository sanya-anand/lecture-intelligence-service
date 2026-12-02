import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ["DATABASE_URL"] = "postgresql+asyncpg://lecture_app:devpassword@localhost/lecture_intelligence_test"
os.environ["DATABASE_URL_SYNC"] = "postgresql+psycopg2://lecture_app:devpassword@localhost/lecture_intelligence_test"
os.environ["REDIS_URL"] = "redis://localhost:6379/1"
os.environ["WHISPER_MODEL"] = "small"
os.environ["WHISPER_DEVICE"] = "cpu"
os.environ["WHISPER_COMPUTE_TYPE"] = "int8"
os.environ["UPLOAD_DIR"] = "data/test_uploads"

import pytest
from httpx import AsyncClient, ASGITransport

from app.db.models import Base, TranscriptionJob, TranscriptSegment
from app.db.session import sync_engine, SyncSessionLocal
from app.main import app


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    Base.metadata.drop_all(sync_engine)
    Base.metadata.create_all(sync_engine)
    yield
    Base.metadata.drop_all(sync_engine)


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture(autouse=True)
def clean_tables():
    """Ensure every test starts with empty tables, so tests don't leak
    state into each other regardless of execution order."""
    with SyncSessionLocal() as session:
        session.execute(TranscriptSegment.__table__.delete())
        session.execute(TranscriptionJob.__table__.delete())
        session.commit()
    yield
