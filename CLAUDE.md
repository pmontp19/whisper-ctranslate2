# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

whisper-ctranslate2 is a drop-in replacement for OpenAI's Whisper CLI that uses CTranslate2 for 2-4x faster inference. It maintains full command-line compatibility with OpenAI Whisper while adding performance optimizations and extra features.

## Development Commands

```bash
# Install development dependencies
pip install -e .[dev]

# Run code formatting and linting
make dev

# Run unit tests
make run-tests

# Run end-to-end tests (requires audio files)
make run-e2e-tests

# Build for release
python -m build

# Upload to PyPI
twine upload dist/*
```

## Code Architecture

The project follows a modular design with clear separation of concerns:

- **whisper_ctranslate2.py**: Main entry point and orchestration
- **commandline.py**: CLI argument parsing (compatible with OpenAI Whisper)
- **transcribe.py**: Core transcription logic using faster-whisper
- **writers.py**: Output format handlers (JSON, VTT, SRT, TSV, etc.)
- **diarization.py**: Speaker diarization using pyannote
- **live.py**: Real-time microphone transcription
- **languages.py**: Language code mappings and validation

## Testing Guidelines

- Unit tests are in `tests/` using nose2 framework
- E2E tests in `e2e-tests/` test real audio files with various configurations
- Tests cover different models (tiny, base, small), devices (cpu, cuda), and features
- When adding new output formats, test both the writer functionality and CLI integration

## CLI Compatibility

This project maintains exact command-line compatibility with OpenAI Whisper. Any changes to commandline.py must preserve existing argument names and behaviors. CTranslate2-specific features are added as additional options without breaking existing functionality.

## Performance Considerations

- Batched inference is automatically used for long audio files
- Quantization is supported for reduced memory usage
- GPU inference falls back to CPU if unavailable
- VAD (Voice Activity Detection) filtering can improve accuracy on noisy audio