import asyncio
import time
from datetime import datetime, timedelta
from typing import Dict, Optional, Callable, List
from .models import JobStatus, TranscriptionJob


class InMemoryJobQueue:
    def __init__(self, max_workers: int = 2, job_timeout: int = 3600, job_retention: int = 86400):
        self.queue = asyncio.Queue()
        self.jobs: Dict[str, TranscriptionJob] = {}
        self.max_workers = max_workers
        self.workers: List[asyncio.Task] = []
        self.job_timeout = job_timeout  # seconds
        self.job_retention = job_retention  # seconds
        self._cleanup_task = None
        self._running = False

    async def start(self):
        """Start the worker pool and cleanup task"""
        if self._running:
            return

        self._running = True

        # Start worker tasks
        for i in range(self.max_workers):
            worker = asyncio.create_task(self._worker(f"worker-{i}"))
            self.workers.append(worker)

        # Start cleanup task
        self._cleanup_task = asyncio.create_task(self._cleanup_old_jobs())

    async def stop(self):
        """Stop all workers and cleanup tasks"""
        self._running = False

        # Cancel workers
        for worker in self.workers:
            worker.cancel()

        # Wait for workers to finish
        if self.workers:
            await asyncio.gather(*self.workers, return_exceptions=True)

        # Cancel cleanup task
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

    async def add_job(self, job: TranscriptionJob):
        """Add a job to the queue"""
        job.created_at = datetime.utcnow().isoformat()
        self.jobs[job.id] = job
        await self.queue.put(job)

    def get_job(self, job_id: str) -> Optional[TranscriptionJob]:
        """Get a job by ID"""
        return self.jobs.get(job_id)

    async def _worker(self, name: str):
        """Worker task that processes jobs from the queue"""
        while self._running:
            try:
                # Get job from queue
                job = await asyncio.wait_for(self.queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            try:
                # Update job status
                job.status = JobStatus.PROCESSING
                job.started_at = datetime.utcnow().isoformat()
                job.progress = 0.0

                # Set timeout for job processing
                try:
                    await asyncio.wait_for(
                        self._process_job(job, name),
                        timeout=self.job_timeout
                    )
                except asyncio.TimeoutError:
                    job.status = JobStatus.FAILED
                    job.error = f"Job timed out after {self.job_timeout} seconds"
                    job.completed_at = datetime.utcnow().isoformat()

            except Exception as e:
                job.status = JobStatus.FAILED
                job.error = str(e)
                job.completed_at = datetime.utcnow().isoformat()
            finally:
                self.queue.task_done()

    async def _process_job(self, job: TranscriptionJob, worker_name: str):
        """Process a single transcription job"""
        from .transcribe_service import TranscriptionService

        service = TranscriptionService()

        def progress_callback(progress: float):
            """Update job progress"""
            job.progress = progress

        try:
            # Run transcription
            result = await service.transcribe_file(job, progress_callback)

            # Update job with result
            job.status = JobStatus.COMPLETED
            job.progress = 100.0
            job.result = result
            job.completed_at = datetime.utcnow().isoformat()

        except Exception as e:
            job.status = JobStatus.FAILED
            job.error = str(e)
            job.completed_at = datetime.utcnow().isoformat()
            raise

    async def _cleanup_old_jobs(self):
        """Periodically clean up old completed/failed jobs"""
        while self._running:
            try:
                await asyncio.sleep(3600)  # Check every hour

                cutoff = datetime.utcnow() - timedelta(seconds=self.job_retention)
                jobs_to_remove = []

                for job_id, job in self.jobs.items():
                    if job.status in [JobStatus.COMPLETED, JobStatus.FAILED]:
                        if job.completed_at:
                            completed_time = datetime.fromisoformat(job.completed_at)
                            if completed_time < cutoff:
                                jobs_to_remove.append(job_id)

                for job_id in jobs_to_remove:
                    del self.jobs[job_id]

            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"Error in cleanup task: {e}")

    def get_stats(self) -> Dict:
        """Get queue statistics"""
        stats = {
            "total_jobs": len(self.jobs),
            "queued": sum(1 for j in self.jobs.values() if j.status == JobStatus.QUEUED),
            "processing": sum(1 for j in self.jobs.values() if j.status == JobStatus.PROCESSING),
            "completed": sum(1 for j in self.jobs.values() if j.status == JobStatus.COMPLETED),
            "failed": sum(1 for j in self.jobs.values() if j.status == JobStatus.FAILED),
            "queue_size": self.queue.qsize(),
            "workers": len(self.workers),
            "max_workers": self.max_workers,
        }
        return stats