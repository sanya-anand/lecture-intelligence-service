# Lecture Intelligence Service

A backend service that transcribes lecture audio into searchable, timestamped text using GPU-accelerated speech recognition. Upload an audio file, and the service transcribes it in the background, making it instantly searchable once done.

## Why this exists

Long lecture recordings are hard to search or reference. This service turns raw audio into a structured, queryable transcript — the kind of pipeline that sits behind tools like lecture-capture platforms, podcast search, or meeting-notes apps.

## Architecture

```
 Client          FastAPI           PostgreSQL          Worker
(upload)  --->   (API)     --->   (job queue)  <---   (GPU, Whisper)
                                        ^
                                        |
                                     Redis
```

- **API** accepts uploads, creates a job in Postgres, and returns immediately — transcription happens asynchronously in the background, so the API never blocks on a long-running task.
- **Worker** polls Postgres for queued jobs using `SELECT ... FOR UPDATE SKIP LOCKED`, which lets multiple worker instances safely share one queue with zero risk of double-processing a job.
- **PostgreSQL** is the single source of truth for job status and transcript segments — the API and worker never talk to each other directly, only through the database.
- **Redis** is provisioned for future real-time status updates; not yet load-bearing in the current flow.
- The whole stack runs in Docker, including GPU passthrough for the worker via the NVIDIA Container Toolkit.

### Why a database queue instead of a message broker (Celery/RabbitMQ/SQS)?

The job table already needs to exist to track status and store results. Using `SKIP LOCKED` on that same table gives safe, concurrent-worker-ready job claiming without introducing and operating a second piece of infrastructure. For this project's scale, that's a simpler, equally correct design.

## Project structure

```
app/
├── api/
│   └── routes.py          # Upload, status, transcript, search endpoints
├── core/
│   └── config.py          # Environment-based settings (pydantic-settings)
├── db/
│   ├── models.py          # SQLAlchemy models: TranscriptionJob, TranscriptSegment
│   └── session.py         # Async engine (API) + sync engine (worker)
├── worker/
│   └── transcribe_worker.py  # Polling loop, SKIP LOCKED claim, faster-whisper
└── main.py                # FastAPI app entrypoint

tests/
├── conftest.py             # Isolated test DB, async test client fixture
├── test_api.py             # API route tests
└── test_worker.py          # Queue-claiming logic tests

scripts/
├── benchmark_whisper.py    # Phase 0 GPU/CPU benchmark harness
└── create_tables.py        # One-off DB table creation

.github/workflows/test.yml  # CI: pytest against fresh Postgres+Redis
docker-compose.yml          # Postgres, Redis, API, worker
Dockerfile.api               # Lean image (no ML deps)
Dockerfile.worker            # Full ML stack + GPU support
locustfile.py                 # Load test scenario
```

## Tech stack

- **API:** FastAPI, async SQLAlchemy, asyncpg
- **Transcription:** faster-whisper (CTranslate2), running on CUDA, float16 precision
- **Database:** PostgreSQL 16
- **Queue coordination:** Postgres `SKIP LOCKED` (no separate message broker needed)
- **Containerization:** Docker Compose, with GPU passthrough
- **Testing:** pytest, httpx, isolated test database
- **CI:** GitHub Actions (Postgres + Redis as service containers)
- **Load testing:** Locust

## Benchmark: choosing the transcription model

Before building the full pipeline, I benchmarked three configurations on a real ~44-minute audio file to validate the hardware could do the job fast enough, rather than guessing:

| Config                 | Speed (x realtime) | Notes                                            |
|-------------------------|---------------------|---------------------------------------------------|
| GPU, `small`, float16    | **15.1x**           | Chosen for production — clean transcripts, fast   |
| CPU, `small`, int8       | 3.5x                | Documented fallback                               |
| CPU, `base`, int8        | 8.7x                | Faster but noticeably lower transcript quality    |

15.1x realtime means a 60-minute lecture transcribes in about 4 minutes. `float16` halves the memory footprint and increases throughput versus full precision, with no meaningful accuracy loss for speech transcription.

## Setup

```bash
git clone https://github.com/sanya-anand/lecture-intelligence-service.git
cd lecture-intelligence-service
docker compose up --build
```

Requires Docker Desktop with WSL2 integration (if on Windows) and an NVIDIA GPU for the production-speed path. Falls back to CPU if no GPU is available (slower — see benchmark above).

### Environment variables

| Variable | Purpose | Example |
|---|---|---|
| `DATABASE_URL` | Async Postgres connection (API) | `postgresql+asyncpg://user:pass@postgres/db` |
| `DATABASE_URL_SYNC` | Sync Postgres connection (worker) | `postgresql+psycopg2://user:pass@postgres/db` |
| `REDIS_URL` | Redis connection | `redis://redis:6379/0` |
| `WHISPER_MODEL` | Model size | `small` |
| `WHISPER_DEVICE` | `cuda` or `cpu` | `cuda` |
| `WHISPER_COMPUTE_TYPE` | Precision | `float16` |

### API usage

```bash
# Upload audio
curl -X POST http://localhost:8000/api/upload -F "file=@lecture.wav"

# Check status
curl http://localhost:8000/api/status/{job_id}

# Get transcript (once status is "done")
curl http://localhost:8000/api/transcript/{job_id}

# Search across all transcripts
curl "http://localhost:8000/api/search?q=keyword"
```

## Testing

```bash
pytest -v
```

10 tests covering:
- **API behavior:** upload validation (rejects bad file types), correct status codes (404 for unknown jobs, 409 for incomplete transcripts), end-to-end transcript retrieval and search correctness
- **Worker queueing logic:** `SKIP LOCKED` correctness (a processing job is never re-claimed), FIFO ordering, correct no-op when the queue is empty

Runs automatically on every push via GitHub Actions, against fresh Postgres/Redis service containers — proving the suite passes in a clean environment, not just on my own machine.

## Load testing: what I found

I load-tested the API with 10 concurrent simulated users uploading audio continuously for about a minute (via Locust).

**Result:** the API itself stayed healthy throughout — 0% failure rate, ~4 requests/sec, median response time of ~100-150ms. But the job queue backed up significantly (261 jobs queued vs. only 4 completed in that window), because a single GPU worker processes jobs serially at roughly 15-20 seconds each.

**This is an expected bottleneck, not a bug.** The system's throughput ceiling is the worker, not the API or database — and because the queue is built on Postgres `SKIP LOCKED`, scaling past this ceiling doesn't require an architecture change. It just requires running additional worker containers in parallel, each safely pulling from the same shared queue with no risk of collision.

On the test hardware (a laptop with a 4GB VRAM GPU and roughly 3.7GB of RAM available to WSL), sustained heavy load also surfaced a real memory constraint — a worker restart under load was terminated by the OS's out-of-memory killer while reloading the model. This is a resource limitation of the development machine rather than the application's design, and it's a useful data point for sizing a real deployment.

## Problems solved during development

Building this surfaced a range of real issues, broadly in three categories:

**Dependency / environment mismatches**
- A newer `av` (PyAV) release had removed a parameter `faster-whisper` still passed internally — fixed by pinning to a compatible version.
- `pip freeze` reported package versions that didn't actually exist on PyPI for the Docker container's Python 3.10 (the real cause: a Python version mismatch between the dev venv and the container's base image) — fixed by aligning the container to the same Python version used in development.

**Infrastructure / networking**
- Docker Desktop's WSL integration silently defaulted to the wrong Docker context, causing `docker` commands to fail with a confusing "socket not found" error.
- GPU libraries (cuBLAS, cuDNN) weren't on the dynamic linker's search path in WSL, requiring an explicit `LD_LIBRARY_PATH` pointing at the pip-installed CUDA libraries — the same fix was later needed inside the Docker worker image.
- An `apt`-based Python version upgrade inside a CUDA base image failed due to a blocked keyserver port in the build network; resolved by switching to a plain Python base image with pip-installed CUDA libraries instead of the NVIDIA CUDA base image.

**Logic / configuration bugs**
- A Postgres healthcheck was checking a database name that didn't exist (defaulted to the username instead of the actual database) — harmless but misleading in logs.
- SQLAlchemy's `Enum` type stored Python member names (`QUEUED`) instead of the lowercase string values used elsewhere in raw SQL queries, causing a silent mismatch — fixed with `values_callable`.
- Async tests failed intermittently with "attached to a different event loop" errors, because pytest-asyncio creates a new event loop per test by default while the database engine was created once at import time — fixed by scoping the event loop to the test session.

## Known limitations / next steps

- Single worker in the current deployment — horizontally scalable via `SKIP LOCKED`, but not yet load-tested with multiple worker replicas running at once
- Redis is provisioned but not yet used for live progress updates
- No authentication/authorization on API endpoints (out of scope for this iteration)
- Planned extension: a retrieval-augmented Q&A layer on top of existing transcripts — semantic search over timestamped segments, quiz generation from lecture content, and topic-weakness tracking across study sessions
