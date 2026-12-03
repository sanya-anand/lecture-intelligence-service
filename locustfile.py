import os
import random

from locust import HttpUser, task, between


AUDIO_PATH = "data/test_audio/lecture_sample_short.wav"


class LectureUploadUser(HttpUser):
    wait_time = between(1, 3)

    @task(3)
    def upload_audio(self):
        if not os.path.exists(AUDIO_PATH):
            return
        with open(AUDIO_PATH, "rb") as f:
            files = {"file": (f"load_test_{random.randint(1, 100000)}.wav", f, "audio/wav")}
            with self.client.post("/api/upload", files=files, catch_response=True) as resp:
                if resp.status_code == 200:
                    job_id = resp.json().get("job_id")
                    if job_id:
                        self.last_job_id = job_id
                    resp.success()
                else:
                    resp.failure(f"Upload failed: {resp.status_code}")

    @task(1)
    def check_status_of_random_job(self):
        job_id = getattr(self, "last_job_id", None)
        if not job_id:
            return
        with self.client.get(f"/api/status/{job_id}", catch_response=True) as resp:
            if resp.status_code == 200:
                resp.success()
            else:
                resp.failure(f"Status check failed: {resp.status_code}")

    @task(1)
    def health_check(self):
        self.client.get("/health")
