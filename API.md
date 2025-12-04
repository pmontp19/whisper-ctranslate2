# whisper-ctranslate2 API

Async REST API for audio transcription using whisper-ctranslate2 with job queue support.

## Quick Start with Docker

### CPU Version
```bash
docker-compose -f docker-compose.api.yml up --build
```

### GPU Version (NVIDIA)
```bash
# Uncomment the GPU service in docker-compose.api.yml
docker-compose -f docker-compose.api.yml up whisper-api-gpu --build
```

## Installation

```bash
# Install with API dependencies
pip install -e .[api]

# Run the API server
whisper-ctranslate2-api
```

## API Endpoints

### Submit Transcription
```http
POST /transcribe
Content-Type: multipart/form-data

file: [audio file]
model: base
language: en
task: transcribe
device: cpu
word_timestamps: true
vad_filter: false
batched: false
```

#### Response
```json
{
  "job_id": "123e4567-e89b-12d3-a456-426614174000",
  "message": "Transcription job submitted successfully",
  "status_url": "/jobs/123e4567-e89b-12d3-a456-426614174000/status"
}
```

### Check Job Status
```http
GET /jobs/{job_id}/status
```

#### Response (Processing)
```json
{
  "job_id": "123e4567-e89b-12d3-a456-426614174000",
  "status": "processing",
  "progress": 45.5,
  "created_at": "2024-01-01T12:00:00"
}
```

#### Response (Completed)
```json
{
  "job_id": "123e4567-e89b-12d3-a456-426614174000",
  "status": "completed",
  "progress": 100.0,
  "result": {
    "text": "Full transcription text...",
    "language": "en",
    "segments": [
      {
        "id": 0,
        "seek": 0,
        "start": 0.0,
        "end": 2.5,
        "text": "Hello world",
        "tokens": [50364, 2425, 1002],
        "temperature": 0.0,
        "avg_logprob": -0.5,
        "compression_ratio": 1.5,
        "no_speech_prob": 0.1
      }
    ],
    "transcription_time": 15.2,
    "audio_file": "audio.wav",
    "word_count": 150
  },
  "created_at": "2024-01-01T12:00:00"
}
```

### List Jobs
```http
GET /jobs?status=completed&limit=10&offset=0
```

### Delete Job
```http
DELETE /jobs/{job_id}
```

### Health Check
```http
GET /health
```

### System Stats
```http
GET /stats
```

## n8n Integration

### Example Workflow

1. **HTTP Request Node** - Submit transcription:
   - Method: POST
   - URL: `http://whisper-api:8000/transcribe`
   - Body: Form Data with file and options
   - Save `job_id` from response

2. **Wait Node** - Poll for completion:
   - Interval: 30 seconds
   - Times: 120 (max 1 hour)

3. **HTTP Request Node** - Check status:
   - Method: GET
   - URL: `http://whisper-api:8000/jobs/{{$json.job_id}}/status`
   - Condition: Continue only when status is "completed" or "failed"

4. **Switch Node** - Handle result:
   - Route 1: status == "completed" → Process transcription
   - Route 2: status == "failed" → Handle error

### JavaScript Code for Polling

```javascript
// Function to poll job status
async function pollJobStatus(jobId, maxAttempts = 120, interval = 30000) {
  for (let i = 0; i < maxAttempts; i++) {
    const response = await fetch(`/jobs/${jobId}/status`);
    const data = await response.json();

    if (data.status === 'completed') {
      return data.result;
    }

    if (data.status === 'failed') {
      throw new Error(data.error);
    }

    await new Promise(resolve => setTimeout(resolve, interval));
  }

  throw new Error('Job timed out');
}

// Usage
const result = await pollJobStatus(jobId);
console.log(result.text);
```

## Configuration

Environment variables:

- `HOST`: Server host (default: 0.0.0.0)
- `PORT`: Server port (default: 8000)
- `MAX_WORKERS`: Number of concurrent transcription jobs (default: 2)
- `UPLOAD_DIR`: Temporary upload directory (default: /tmp/uploads)
- `MODEL_CACHE_DIR`: Model cache directory (default: /app/models)
- `JOB_TIMEOUT`: Job timeout in seconds (default: 3600)
- `JOB_RETENTION`: Job retention time in seconds (default: 86400)

## Supported Audio Formats

- WAV (.wav)
- MP3 (.mp3)
- FLAC (.flac)
- M4A (.m4a)
- OGG (.ogg)
- WebM (.webm)

Maximum file size: 2GB (configurable)

## Transcription Options

### Model Sizes
- `tiny` (39M, ~32MB)
- `base` (74M, ~142MB)
- `small` (244M, ~466MB)
- `medium` (769M, ~1.5GB)
- `large-v1` (1550M, ~2.9GB)
- `large-v2` (1550M, ~2.9GB)
- `large-v3` (1550M, ~2.9GB)
- `large` (1550M, ~2.9GB)

### Tasks
- `transcribe`: Transcribe audio to text in source language
- `translate`: Transcribe and translate to English

### Devices
- `auto`: Automatically select best available device
- `cpu`: Force CPU inference
- `cuda`: Force CUDA GPU inference

### Additional Options
- `language`: Language code (e.g., 'en', 'es', 'fr')
- `word_timestamps`: Include word-level timestamps
- `vad_filter`: Enable voice activity detection
- `batched`: Enable batched inference for long files
- `temperature`: Sampling temperature (0.0-1.0)
- `beam_size`: Beam size for decoding (1-10)

## Error Handling

### HTTP Status Codes
- `200`: Success
- `400`: Bad request (invalid file or options)
- `404`: Job not found
- `500`: Server error

### Job Statuses
- `queued`: Job is waiting in queue
- `processing`: Job is being transcribed
- `completed`: Job finished successfully
- `failed`: Job failed with error

## Performance Tips

1. **GPU Acceleration**: Use CUDA-enabled Docker for 5-10x speedup
2. **Batch Processing**: Enable `batched=true` for files > 10 minutes
3. **Model Selection**: Use smallest model that meets accuracy needs
4. **VAD Filter**: Enable `vad_filter=true` for noisy audio
5. **Worker Count**: Set `MAX_WORKERS` to number of CPU cores (GPU: 1-2)

## Security Notes

- Files are temporarily stored and deleted after job completion
- No persistent storage of audio data
- Configure firewall to restrict API access
- Use HTTPS in production with reverse proxy