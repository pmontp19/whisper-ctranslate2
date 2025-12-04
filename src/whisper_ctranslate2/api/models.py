from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
import uuid


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TranscriptionOptions(BaseModel):
    model: str = Field(default="base", description="Whisper model size")
    language: Optional[str] = Field(default=None, description="Language code (e.g., 'en', 'es')")
    task: str = Field(default="transcribe", description="Task: transcribe or translate")
    device: str = Field(default="auto", description="Device: auto, cpu, or cuda")
    compute_type: str = Field(default="default", description="Compute type")
    temperature: float = Field(default=0.0, description="Temperature for sampling")
    best_of: int = Field(default=5, description="Number of candidates when sampling")
    beam_size: int = Field(default=5, description="Beam size for decoding")
    word_timestamps: bool = Field(default=False, description="Add word-level timestamps")
    vad_filter: bool = Field(default=False, description="Enable voice activity detection")
    batched: bool = Field(default=False, description="Enable batched inference")
    batch_size: int = Field(default=24, description="Batch size for batched inference")

    # Additional whisper options
    patience: float = Field(default=1.0)
    length_penalty: float = Field(default=1.0)
    repetition_penalty: float = Field(default=1.0)
    no_repeat_ngram_size: int = Field(default=0)
    log_prob_threshold: Optional[float] = Field(default=None)
    no_speech_threshold: Optional[float] = Field(default=None)
    compression_ratio_threshold: Optional[float] = Field(default=None)
    condition_on_previous_text: bool = Field(default=True)
    initial_prompt: Optional[str] = Field(default=None)
    prefix: Optional[str] = Field(default=None)
    hotwords: Optional[str] = Field(default=None)
    suppress_blank: bool = Field(default=True)
    suppress_tokens: Optional[str] = Field(default=None)
    prepend_punctuations: str = Field(default="\"'¿([{-")
    append_punctuations: str = Field(default="\"'.。,，!！?？:：\")]、")


class TranscriptionJob(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: JobStatus = JobStatus.QUEUED
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    audio_path: str
    options: TranscriptionOptions
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    progress: float
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: Optional[str] = None


class TranscriptionRequest(BaseModel):
    options: TranscriptionOptions = Field(default_factory=TranscriptionOptions)


class TranscriptionResponse(BaseModel):
    job_id: str
    message: str
    status_url: str