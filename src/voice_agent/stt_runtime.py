"""Single source of truth for running the exported STT model.

Phase 1 evaluation and Phase 2 (Pipecat) both import this, so the hotword list,
anti-hallucination thresholds and language settings can never drift between the
offline "we beat the baseline" claim and the live agent.

Anti-hallucination settings and why:
  ``condition_on_previous_text=False``  breaks the self-reinforcing repetition
                                       loop Whisper falls into on long silence.
  ``no_speech_threshold`` + ``log_prob_threshold``  drop low-confidence silence
                                       decodes instead of emitting "Thank you."
  ``compression_ratio_threshold``      rejects degenerate looping output.
  ``temperature=0``                    deterministic; no fallback re-decodes.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .config import PROJECT_ROOT
from .utils.audio import TARGET_SR
from .utils.logging import get_logger

__all__ = [
    "SttRuntimeConfig",
    "FasterWhisperTranscriber",
    "load_hotwords",
    "load_runtime_config",
]

logger = get_logger("stt_runtime")

RUNTIME_CONFIG_NAME = "stt_runtime.json"


@dataclass
class SttRuntimeConfig:
    model_dir: str
    device: str = "cuda"
    compute_type: str = "int8_float16"
    language: Optional[str] = None          # None => auto (required for Hinglish)
    task: str = "transcribe"
    beam_size: int = 1                       # greedy: minimum latency
    best_of: int = 1
    temperature: float = 0.0
    condition_on_previous_text: bool = False
    no_speech_threshold: float = 0.6
    log_prob_threshold: float = -1.0
    compression_ratio_threshold: float = 2.4
    vad_filter: bool = False                 # Phase 2 has its own Silero VAD
    initial_prompt: Optional[str] = None
    hotwords: List[str] = field(default_factory=list)
    cpu_threads: int = 4
    num_workers: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_hotwords(path: Optional[str | Path] = None) -> List[str]:
    """Read ``configs/hotwords_techsupport.txt`` (one term per line, # comments)."""
    resolved = Path(path) if path else PROJECT_ROOT / "configs" / "hotwords_techsupport.txt"
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if not resolved.exists():
        logger.warning("hotword file %s not found; continuing without biasing", resolved)
        return []
    terms: List[str] = []
    for line in resolved.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            terms.append(line)
    logger.info("loaded %d hotwords from %s", len(terms), resolved)
    return terms


def load_runtime_config(ct2_dir: str | Path, overrides: Optional[Dict[str, Any]] = None) -> SttRuntimeConfig:
    """Load ``stt_runtime.json`` written by ``export_stt.py`` (or build a default)."""
    ct2_dir = Path(ct2_dir)
    config_path = ct2_dir / RUNTIME_CONFIG_NAME
    payload: Dict[str, Any] = {}
    if config_path.exists():
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        logger.warning("no %s in %s; falling back to defaults", RUNTIME_CONFIG_NAME, ct2_dir)
        payload = {"model_dir": str(ct2_dir), "hotwords": load_hotwords()}
    payload.setdefault("model_dir", str(ct2_dir))
    payload.update(overrides or {})
    return SttRuntimeConfig(**{k: v for k, v in payload.items() if k in SttRuntimeConfig.__annotations__})


class FasterWhisperTranscriber:
    """Thin, latency-instrumented wrapper around ``faster_whisper.WhisperModel``."""

    def __init__(self, config: SttRuntimeConfig) -> None:
        from faster_whisper import WhisperModel

        self.config = config
        self.model = WhisperModel(
            config.model_dir,
            device=config.device,
            compute_type=config.compute_type,
            cpu_threads=config.cpu_threads,
            num_workers=config.num_workers,
        )
        self._supports_hotwords = True
        logger.info(
            "faster-whisper loaded: dir=%s device=%s compute=%s lang=%s hotwords=%d",
            config.model_dir, config.device, config.compute_type, config.language, len(config.hotwords),
        )

    def _kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "language": self.config.language,
            "task": self.config.task,
            "beam_size": self.config.beam_size,
            "best_of": self.config.best_of,
            "temperature": self.config.temperature,
            "condition_on_previous_text": self.config.condition_on_previous_text,
            "no_speech_threshold": self.config.no_speech_threshold,
            "log_prob_threshold": self.config.log_prob_threshold,
            "compression_ratio_threshold": self.config.compression_ratio_threshold,
            "vad_filter": self.config.vad_filter,
            "initial_prompt": self.config.initial_prompt,
        }
        if self._supports_hotwords and self.config.hotwords:
            kwargs["hotwords"] = " ".join(self.config.hotwords)
        return kwargs

    @staticmethod
    def _as_float32(wav, sr: int = TARGET_SR) -> np.ndarray:
        if isinstance(wav, torch.Tensor):
            array = wav.detach().cpu().float().numpy()
        else:
            array = np.asarray(wav, dtype=np.float32)
        if array.ndim == 2:
            array = array.mean(axis=0)
        if sr != TARGET_SR:
            import torchaudio

            array = (
                torchaudio.functional.resample(torch.from_numpy(array), sr, TARGET_SR).numpy()
            )
        return np.ascontiguousarray(array, dtype=np.float32)

    def transcribe(self, wav, sr: int = TARGET_SR) -> Dict[str, Any]:
        """Transcribe one utterance. Returns text + segment detail + latency."""
        audio = self._as_float32(wav, sr)
        started = time.perf_counter()
        try:
            segments, info = self.model.transcribe(audio, **self._kwargs())
        except TypeError as exc:
            if "hotwords" not in str(exc):
                raise
            # older faster-whisper without `hotwords`; degrade to initial_prompt only
            self._supports_hotwords = False
            logger.warning("faster-whisper build lacks `hotwords`; using initial_prompt only")
            segments, info = self.model.transcribe(audio, **self._kwargs())

        collected = list(segments)  # generator: decoding happens here
        latency_ms = (time.perf_counter() - started) * 1000.0
        text = " ".join(seg.text.strip() for seg in collected).strip()
        avg_logprob = float(np.mean([seg.avg_logprob for seg in collected])) if collected else 0.0
        no_speech = float(np.mean([seg.no_speech_prob for seg in collected])) if collected else 1.0
        return {
            "text": text,
            "language": getattr(info, "language", self.config.language),
            "language_probability": float(getattr(info, "language_probability", 0.0)),
            "duration_s": float(getattr(info, "duration", len(audio) / TARGET_SR)),
            "latency_ms": latency_ms,
            "rtf": latency_ms / max(float(getattr(info, "duration", len(audio) / TARGET_SR)) * 1000.0, 1e-6),
            "avg_logprob": avg_logprob,
            "no_speech_prob": no_speech,
            "num_segments": len(collected),
        }

    def transcribe_batch(self, waveforms, sr: int = TARGET_SR) -> List[Dict[str, Any]]:
        return [self.transcribe(wav, sr) for wav in waveforms]


def write_runtime_config(ct2_dir: str | Path, config: SttRuntimeConfig) -> Path:
    ct2_dir = Path(ct2_dir)
    ct2_dir.mkdir(parents=True, exist_ok=True)
    out_path = ct2_dir / RUNTIME_CONFIG_NAME
    out_path.write_text(json.dumps(config.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
