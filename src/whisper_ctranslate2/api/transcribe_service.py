import os
import sys
import datetime
import traceback
import warnings
from typing import Dict, Any, Optional, Callable
import asyncio

from whisper_ctranslate2.transcribe import Transcribe, TranscriptionOptions
from whisper_ctranslate2.languages import from_language_to_iso_code
from whisper_ctranslate2.diarization import Diarization

from .models import JobStatus, TranscriptionJob


class TranscriptionService:
    """Service to handle transcription using whisper-ctranslate2"""

    def __init__(self):
        self.model_cache = {}  # Simple in-memory model cache

    async def transcribe_file(
        self,
        job: TranscriptionJob,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> Dict[str, Any]:
        """Transcribe an audio file with progress tracking"""
        try:
            # Prepare options
            options = self._prepare_transcription_options(job.options)

            # Initialize transcribe object
            transcribe = Transcribe(
                job.options.model,
                job.options.device,
                device_index=0,  # Use default device index
                compute_type=job.options.compute_type,
                threads=0,  # Use default
                cache_directory=None,  # Use default
                local_files_only=False,
                batched=job.options.batched,
                batch_size=job.options.batch_size if job.options.batched else 24,
            )

            # Get language
            language = self._get_language(job.options.language, job.options.model)

            # Run transcription
            start_time = datetime.datetime.now()
            result = await self._run_inference(
                transcribe,
                job.audio_path,
                job.options.task,
                language,
                False,  # verbose
                options,
                progress_callback
            )

            # Format result
            transcription_time = datetime.datetime.now() - start_time
            formatted_result = self._format_result(
                result,
                job.audio_path,
                language,
                transcription_time.total_seconds()
            )

            return formatted_result

        except Exception as e:
            error_details = traceback.format_exc()
            raise RuntimeError(f"Transcription failed: {str(e)}\n{error_details}")

    def _prepare_transcription_options(self, api_options) -> TranscriptionOptions:
        """Convert API options to TranscriptionOptions"""
        # Handle temperature
        temperature = [api_options.temperature]

        # Handle suppress_tokens
        suppress_tokens = []
        if api_options.suppress_tokens:
            suppress_tokens = [int(t.strip()) for t in api_options.suppress_tokens.split(",") if t.strip()]

        return TranscriptionOptions(
            beam_size=api_options.beam_size,
            best_of=api_options.best_of,
            patience=api_options.patience,
            length_penalty=api_options.length_penalty,
            repetition_penalty=api_options.repetition_penalty,
            no_repeat_ngram_size=api_options.no_repeat_ngram_size,
            log_prob_threshold=api_options.log_prob_threshold,
            no_speech_threshold=api_options.no_speech_threshold,
            compression_ratio_threshold=api_options.compression_ratio_threshold,
            condition_on_previous_text=api_options.condition_on_previous_text,
            temperature=temperature,
            prompt_reset_on_temperature=0.5,  # Default
            initial_prompt=api_options.initial_prompt,
            prefix=api_options.prefix,
            hotwords=api_options.hotwords,
            suppress_blank=api_options.suppress_blank,
            suppress_tokens=suppress_tokens,
            word_timestamps=api_options.word_timestamps,
            print_colors=False,  # Always false for API
            prepend_punctuations=api_options.prepend_punctuations,
            append_punctuations=api_options.append_punctuations,
            hallucination_silence_threshold=None,  # Default
            vad_filter=api_options.vad_filter,
            vad_threshold=None,  # Default
            vad_min_speech_duration_ms=None,  # Default
            vad_max_speech_duration_s=None,  # Default
            vad_min_silence_duration_ms=None,  # Default
            multilingual=True,  # Default
        )

    def _get_language(self, language: Optional[str], model: str) -> Optional[str]:
        """Get and validate language code"""
        if language:
            return from_language_to_iso_code(language)

        # Check if using English-only model
        if model.endswith(".en"):
            warnings.warn(f"{model} is an English-only model, using English")
            return "en"

        return None  # Auto-detect

    async def _run_inference(
        self,
        transcribe: Transcribe,
        audio_path: str,
        task: str,
        language: Optional[str],
        verbose: bool,
        options: TranscriptionOptions,
        progress_callback: Optional[Callable[[float], None]] = None,
    ):
        """Run inference with progress tracking using existing method"""
        try:
            # Run inference using the existing method
            # The inference method returns a dict with text, segments, and language
            result = transcribe.inference(
                audio=audio_path,
                task=task,
                language=language,
                verbose=verbose,
                live=False,
                options=options,
            )

            # Get segments from the result
            segments = result.get("segments", [])
            total_segments = len(segments)

            # Process segments and report progress
            for i, segment in enumerate(segments):
                # Report progress based on segments processed
                if progress_callback and total_segments > 0:
                    progress = min(100, ((i + 1) / total_segments) * 100)
                    progress_callback(progress)

                # Yield control to event loop
                await asyncio.sleep(0)

            # Add additional metadata to the result
            if progress_callback:
                progress_callback(100.0)

            return result

        except Exception as e:
            raise RuntimeError(f"Inference failed: {str(e)}")

    def _format_result(
        self,
        result: Dict[str, Any],
        audio_path: str,
        language: Optional[str],
        transcription_time: float,
    ) -> Dict[str, Any]:
        """Format transcription result for API response"""
        # Combine all segment text
        full_text = ""
        for segment in result.get("segments", []):
            full_text += segment.get("text", "")

        # Build formatted result
        formatted = {
            "text": full_text.strip(),
            "language": result.get("language"),
            "language_probability": result.get("language_probability"),
            "segments": result.get("segments", []),
            "transcription_time": transcription_time,
            "audio_file": os.path.basename(audio_path),
            "word_count": len(full_text.split()) if full_text else 0,
        }

        return formatted

    async def transcribe_with_diarization(
        self,
        job: TranscriptionJob,
        hf_token: str,
        speaker_num: Optional[int] = None,
        speaker_name: Optional[str] = None,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> Dict[str, Any]:
        """Transcribe with speaker diarization"""
        # First run diarization
        diarization_time = 0

        try:
            from diarization import Diarization

            # Initialize diarization model
            diarize_model = Diarization(
                use_auth_token=hf_token,
                device=job.options.device if job.options.device != "auto" else "cpu",
                num_speakers=speaker_num,
            )

            # Run diarization
            start_time = datetime.datetime.now()
            diarize_segments = diarize_model.run_model(job.audio_path)
            diarization_time = (datetime.datetime.now() - start_time).total_seconds()

            # Run transcription
            result = await self.transcribe_file(job, progress_callback)

            # Assign speakers to segments
            diarized_result = diarize_model.assign_speakers_to_segments(
                diarize_segments, result, speaker_name
            )

            # Add diarization metadata
            diarized_result["diarization_time"] = diarization_time
            diarized_result["num_speakers"] = speaker_num or "auto"

            return diarized_result

        except Exception as e:
            error_details = traceback.format_exc()
            raise RuntimeError(f"Diarization failed: {str(e)}\n{error_details}")