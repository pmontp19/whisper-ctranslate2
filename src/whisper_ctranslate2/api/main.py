import os
import uuid
import aiofiles
import asyncio
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from .models import (
    JobStatus,
    TranscriptionJob,
    JobStatusResponse,
    TranscriptionRequest,
    TranscriptionResponse,
    TranscriptionOptions,
)
from .queue import InMemoryJobQueue

# Configuration
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "/tmp/uploads")
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 2 * 1024 * 1024 * 1024))  # 2GB
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm"}
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "2"))

# Ensure upload directory exists
Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

# Initialize FastAPI app
app = FastAPI(
    title="whisper-ctranslate2 API",
    description="Async API for audio transcription using whisper-ctranslate2",
    version="0.1.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global job queue
job_queue = InMemoryJobQueue(max_workers=MAX_WORKERS)


@app.on_event("startup")
async def startup_event():
    """Initialize the job queue on startup"""
    await job_queue.start()


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    await job_queue.stop()


def validate_audio_file(file: UploadFile) -> bool:
    """Validate uploaded file is an audio file"""
    # Check file extension
    if not file.filename:
        return False

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        return False

    # Check file size if content-length is provided
    if hasattr(file, 'size') and file.size and file.size > MAX_FILE_SIZE:
        return False

    return True


async def save_uploaded_file(file: UploadFile) -> str:
    """Save uploaded file to disk and return file path"""
    # Generate unique filename
    file_id = str(uuid.uuid4())
    file_ext = Path(file.filename).suffix if file.filename else ""
    filename = f"{file_id}{file_ext}"
    file_path = os.path.join(UPLOAD_DIR, filename)

    # Save file
    async with aiofiles.open(file_path, 'wb') as f:
        content = await file.read()
        await f.write(content)

    return file_path


@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "whisper-ctranslate2 API", "version": "0.1.0"}


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    stats = job_queue.get_stats()
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "queue_stats": stats,
    }


@app.post("/transcribe", response_model=TranscriptionResponse)
async def submit_transcription(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model: str = Form(default="base"),
    language: Optional[str] = Form(default=None),
    task: str = Form(default="transcribe"),
    device: str = Form(default="auto"),
    compute_type: str = Form(default="default"),
    temperature: float = Form(default=0.0),
    word_timestamps: bool = Form(default=False),
    vad_filter: bool = Form(default=False),
    batched: bool = Form(default=False),
):
    """Submit an audio file for transcription"""
    # Validate file
    if not validate_audio_file(file):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file. Allowed formats: {', '.join(ALLOWED_EXTENSIONS)}, max size: {MAX_FILE_SIZE // (1024*1024)}MB"
        )

    # Save uploaded file
    try:
        audio_path = await save_uploaded_file(file)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    # Create transcription options
    options = TranscriptionOptions(
        model=model,
        language=language,
        task=task,
        device=device,
        compute_type=compute_type,
        temperature=temperature,
        word_timestamps=word_timestamps,
        vad_filter=vad_filter,
        batched=batched,
    )

    # Create job
    job = TranscriptionJob(
        audio_path=audio_path,
        options=options,
    )

    # Add to queue
    await job_queue.add_job(job)

    return TranscriptionResponse(
        job_id=job.id,
        message="Transcription job submitted successfully",
        status_url=f"/jobs/{job.id}/status"
    )


@app.get("/jobs/{job_id}/status", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """Get the status of a transcription job"""
    job = job_queue.get_job(job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return JobStatusResponse(
        job_id=job.id,
        status=job.status,
        progress=job.progress,
        result=job.result,
        error=job.error,
        created_at=job.created_at,
    )


@app.get("/jobs")
async def list_jobs(
    status: Optional[JobStatus] = None,
    limit: int = 100,
    offset: int = 0
):
    """List all jobs (with optional filtering)"""
    jobs = list(job_queue.jobs.values())

    # Filter by status if specified
    if status:
        jobs = [j for j in jobs if j.status == status]

    # Sort by creation time (newest first)
    jobs.sort(key=lambda j: j.created_at or "", reverse=True)

    # Apply pagination
    total = len(jobs)
    jobs = jobs[offset:offset + limit]

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "jobs": [
            {
                "id": j.id,
                "status": j.status,
                "progress": j.progress,
                "created_at": j.created_at,
                "started_at": j.started_at,
                "completed_at": j.completed_at,
            }
            for j in jobs
        ]
    }


@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    """Delete a job (only completed or failed jobs)"""
    job = job_queue.get_job(job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job.status not in [JobStatus.COMPLETED, JobStatus.FAILED]:
        raise HTTPException(
            status_code=400,
            detail="Cannot delete job that is not completed or failed"
        )

    # Remove job and clean up file
    del job_queue.jobs[job_id]
    try:
        if os.path.exists(job.audio_path):
            os.remove(job.audio_path)
    except Exception:
        pass

    return {"message": f"Job {job_id} deleted successfully"}


@app.get("/stats")
async def get_stats():
    """Get queue and system statistics"""
    return {
        "queue": job_queue.get_stats(),
        "system": {
            "upload_dir": UPLOAD_DIR,
            "max_file_size": MAX_FILE_SIZE,
            "allowed_extensions": list(ALLOWED_EXTENSIONS),
        }
    }


def run():
    """Run the API server"""
    uvicorn.run(
        "whisper_ctranslate2.api.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
        workers=1,
    )


if __name__ == "__main__":
    run()