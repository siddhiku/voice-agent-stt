"""Audio I/O + DSP primitives shared by the data pipeline and telemetry code.

Design rules:
  * Everything internal is ``torch.float32`` mono at 16 kHz (Whisper's rate),
    shape ``(num_samples,)``.
  * Decoding uses ``soundfile``/``libsndfile`` rather than ``torchaudio.load``,
    because recent torchaudio releases delegate decode to torchcodec and that is
    not reliably available on free Kaggle/Colab images. Encoding uses
    ``soundfile`` too, so the on-disk corpus stays a plain PCM-16 WAV inside
    parquet -- fast, seekable and dependency-light at train time.
  * Resampling is torchaudio's Kaiser-window resampler (good enough for
    narrowband/telephony simulations and deterministic across runs).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import soundfile as sf
import torch
import torchaudio

__all__ = [
    "TARGET_SR",
    "to_mono",
    "resample_audio",
    "peak_normalize",
    "rms_dbfs",
    "duration_seconds",
    "decode_audio_bytes",
    "decode_hf_audio",
    "load_audio_file",
    "encode_wav_bytes",
]

TARGET_SR = 16_000


def to_mono(wav: torch.Tensor) -> torch.Tensor:
    """Collapse ``(channels, n)`` or ``(1, n)`` to ``(n,)``."""
    if wav.dim() == 2:
        wav = wav.mean(dim=0)
    elif wav.dim() != 1:
        raise ValueError(f"Unexpected waveform rank: {wav.shape}")
    return wav.contiguous()


def resample_audio(wav: torch.Tensor, orig_sr: int, target_sr: int = TARGET_SR) -> torch.Tensor:
    if orig_sr == target_sr:
        return wav
    return torchaudio.functional.resample(wav, orig_freq=orig_sr, new_freq=target_sr)


def peak_normalize(wav: torch.Tensor, target_dbfs: float = -3.0) -> torch.Tensor:
    peak = wav.abs().max()
    if peak <= 1e-8:
        return wav
    return wav * (10 ** (target_dbfs / 20.0) / peak)


def rms_dbfs(wav: torch.Tensor) -> float:
    if wav.numel() == 0:
        return -120.0
    rms = torch.sqrt(torch.mean(wav.float() ** 2)).clamp_min(1e-8)
    return float(20.0 * torch.log10(rms))


def duration_seconds(wav: torch.Tensor, sr: int = TARGET_SR) -> float:
    return float(wav.shape[-1]) / float(sr)


def decode_audio_bytes(payload: bytes, target_sr: int = TARGET_SR) -> torch.Tensor:
    with sf.SoundFile(io.BytesIO(payload)) as handle:
        wav = torch.from_numpy(handle.read(dtype="float32", always_2d=True).T.copy())
        sr = handle.samplerate
    return resample_audio(to_mono(wav), sr, target_sr)


def load_audio_file(path: str | Path, target_sr: int = TARGET_SR) -> torch.Tensor:
    with sf.SoundFile(str(path)) as handle:
        wav = torch.from_numpy(handle.read(dtype="float32", always_2d=True).T.copy())
        sr = handle.samplerate
    return resample_audio(to_mono(wav), sr, target_sr)


def decode_hf_audio(value: Any, target_sr: int = TARGET_SR) -> torch.Tensor:
    """Decode whatever an HF ``datasets`` *streaming* sample hands us.

    Streaming samples are not decoded by the ``Audio`` feature, so the value can
    be a dict with ``array``+``sampling_rate``, a dict with ``bytes``/``path``,
    a raw bytes object, or a plain path string. All four appear in the wild.
    """
    if isinstance(value, Mapping):
        if value.get("array") is not None:
            array = np.asarray(value["array"], dtype=np.float32)
            if array.ndim == 2 and array.shape[0] <= 8:  # (channels, n)
                array = array.mean(axis=0)
            return resample_audio(
                torch.from_numpy(np.ascontiguousarray(array.reshape(-1))),
                int(value.get("sampling_rate", target_sr)),
                target_sr,
            )
        if value.get("bytes"):
            return decode_audio_bytes(value["bytes"], target_sr)
        if value.get("path"):
            return load_audio_file(value["path"], target_sr)
    if isinstance(value, (bytes, bytearray)):
        return decode_audio_bytes(bytes(value), target_sr)
    if isinstance(value, (str, Path)):
        return load_audio_file(value, target_sr)
    # datasets>=3 may already have decoded to a torch tensor / ndarray
    if isinstance(value, torch.Tensor):
        return resample_audio(to_mono(value.float()), target_sr, target_sr)
    if isinstance(value, np.ndarray):
        return resample_audio(to_mono(torch.from_numpy(value.astype(np.float32))), target_sr, target_sr)
    raise TypeError(f"Unsupported audio payload type: {type(value)!r}")


def encode_wav_bytes(wav: torch.Tensor, sr: int = TARGET_SR, subtype: str = "PCM_16") -> bytes:
    """Encode to an in-memory WAV. PCM_16 keeps 1 hour ~= 115 MB, as planned."""
    buffer = io.BytesIO()
    sf.write(buffer, wav.detach().cpu().numpy(), sr, format="WAV", subtype=subtype)
    return buffer.getvalue()
