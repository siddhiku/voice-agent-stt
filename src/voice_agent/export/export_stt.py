"""Merge the LoRA adapter and quantize to CTranslate2 for ``faster-whisper``.

    python -m voice_agent.export.export_stt --config configs/stt_lora_whisper_turbo.yaml

Pipeline
--------
    final-adapter (LoRA)  --merge-->  stt-merged-fp16  --INT8-->  stt-ct2-int8
                                                                       |
                                                        stt_runtime.json (hotwords,
                                                        thresholds, language) for Phase 2

Notes
-----
* The merge runs on **CPU in float32**. Doing it on the T4 doubles peak memory
  for no benefit, and the merged checkpoint is written once anyway.
* ``int8`` is the right target for CPU/edge; ``int8_float16`` is measurably faster
  on a T4 GPU. Both are written into ``stt_runtime.json`` so Phase 2 picks the
  correct one per device without you editing code.
* CTranslate2 needs the tokenizer + feature-extractor side files next to the
  weights. We copy only the ones that actually exist, so this does not break when
  a transformers version renames a file.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import PROJECT_ROOT, load_config
from ..stt_runtime import (
    FasterWhisperTranscriber,
    SttRuntimeConfig,
    load_hotwords,
    write_runtime_config,
)
from ..utils.logging import get_logger, log_kv, stage_timer

logger = get_logger("export.export_stt")

CT2_SIDE_FILES = [
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "generation_config.json",
    "normalizer.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
]


def merge_lora(base_model: str, adapter_dir: Path, merged_dir: Path) -> Path:
    """Merge LoRA weights into the base model and save a standalone fp16 model."""
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    with stage_timer(logger, "merge_lora", base_model=base_model, adapter=str(adapter_dir)):
        model = WhisperForConditionalGeneration.from_pretrained(
            base_model, torch_dtype=torch.float32, low_cpu_mem_usage=True
        )
        peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
        merged = peft_model.merge_and_unload()
        merged = merged.to(torch.float16)

        if merged.config.forced_decoder_ids is not None:
            merged.config.forced_decoder_ids = None
        if getattr(merged.generation_config, "forced_decoder_ids", None) is not None:
            merged.generation_config.forced_decoder_ids = None

        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(merged_dir), safe_serialization=True)

        try:
            processor = WhisperProcessor.from_pretrained(str(adapter_dir))
        except Exception:
            processor = WhisperProcessor.from_pretrained(base_model)
        processor.save_pretrained(str(merged_dir))
    logger.info("merged model -> %s", merged_dir)
    return merged_dir


def convert_to_ct2(merged_dir: Path, ct2_dir: Path, quantization: str = "int8") -> Path:
    """Convert the merged HF checkpoint to CTranslate2."""
    from ctranslate2.converters import TransformersConverter

    if ct2_dir.exists():
        shutil.rmtree(ct2_dir)

    copy_files = [name for name in CT2_SIDE_FILES if (merged_dir / name).exists()]
    logger.info("converting to CTranslate2 (quantization=%s, side files=%s)", quantization, copy_files)

    with stage_timer(logger, "ct2_convert", quantization=quantization):
        converter = TransformersConverter(str(merged_dir), low_cpu_mem_usage=True)
        converter.convert(str(ct2_dir), quantization=quantization, copy_files=copy_files, force=True)
    logger.info("CTranslate2 model -> %s", ct2_dir)
    return ct2_dir


def smoke_test(ct2_dir: Path, cfg, audio_path: Optional[str] = None) -> Dict[str, Any]:
    """Load with faster-whisper and transcribe either a file or 1s of silence."""
    import torch

    export_cfg = cfg.get("export", {}) or {}
    config = SttRuntimeConfig(
        model_dir=str(ct2_dir),
        device="cuda" if torch.cuda.is_available() else "cpu",
        compute_type=export_cfg.get(
            "compute_type_gpu" if torch.cuda.is_available() else "compute_type_cpu",
            "int8_float16" if torch.cuda.is_available() else "int8",
        ),
        hotwords=load_hotwords(),
        initial_prompt="Technical support call. Mixed Hindi and English.",
    )
    transcriber = FasterWhisperTranscriber(config)

    if audio_path:
        from ..utils.audio import load_audio_file

        wav = load_audio_file(audio_path)
    else:
        logger.info("no --audio supplied; smoke-testing on 1s of silence")
        wav = torch.zeros(int(1.0 * 16_000), dtype=torch.float32)

    result = transcriber.transcribe(wav)
    log_kv(logger, "smoke_test", {
        "text": repr(result["text"][:120]),
        "latency_ms": round(result["latency_ms"], 1),
        "rtf": round(result["rtf"], 3),
        "language": result["language"],
    })
    return result


def _resolve(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


def export(cfg, args: argparse.Namespace) -> Dict[str, Any]:
    run_dir = _resolve(cfg.get("train", {}).get("output_dir", "artifacts/stt-lora-hinglish"))
    export_cfg = cfg.get("export", {}) or {}
    merged_dir = _resolve(export_cfg.get("merged_dir", "artifacts/stt-merged-fp16"))
    ct2_dir = _resolve(export_cfg.get("ct2_dir", "artifacts/stt-ct2-int8"))

    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else run_dir / "final-adapter"
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"No LoRA adapter at {adapter_dir}. Run train_stt.py first, or pass --adapter-dir."
        )

    base_model = (cfg.get("model", {}) or {})["base_model"]

    if args.skip_merge and (merged_dir / "model.safetensors").exists():
        logger.info("reusing existing merged model at %s", merged_dir)
    else:
        merge_lora(base_model, adapter_dir, merged_dir)

    if args.skip_convert and ct2_dir.exists():
        logger.info("reusing existing CTranslate2 model at %s", ct2_dir)
    else:
        convert_to_ct2(merged_dir, ct2_dir, export_cfg.get("quantization", "int8"))

    runtime_config = SttRuntimeConfig(
        model_dir=str(ct2_dir),
        device="cuda",
        compute_type=export_cfg.get("compute_type_gpu", "int8_float16"),
        language=(cfg.get("model", {}) or {}).get("language"),  # None => Hinglish auto-detect
        beam_size=1,
        temperature=float((cfg.get("eval", {}) or {}).get("temperature", 0.0)),
        condition_on_previous_text=bool(
            (cfg.get("eval", {}) or {}).get("condition_on_previous_text", False)
        ),
        no_speech_threshold=float((cfg.get("eval", {}) or {}).get("no_speech_threshold", 0.6)),
        log_prob_threshold=float((cfg.get("eval", {}) or {}).get("log_prob_threshold", -1.0)),
        compression_ratio_threshold=float(
            (cfg.get("eval", {}) or {}).get("compression_ratio_threshold", 2.4)
        ),
        vad_filter=False,
        initial_prompt="Technical support call. Mixed Hindi and English.",
        hotwords=load_hotwords(),
    )
    config_path = write_runtime_config(ct2_dir, runtime_config)

    summary: Dict[str, Any] = {
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir),
        "ct2_dir": str(ct2_dir),
        "runtime_config": str(config_path),
        "quantization": export_cfg.get("quantization", "int8"),
        "num_hotwords": len(runtime_config.hotwords),
    }
    if args.smoke:
        summary["smoke_test"] = smoke_test(ct2_dir, cfg, args.audio)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge LoRA and quantize to CTranslate2.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--adapter-dir", default=None, help="override the LoRA adapter path")
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="load with faster-whisper and transcribe")
    parser.add_argument("--audio", default=None, help="optional wav to transcribe in the smoke test")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cfg = load_config(args.config, args.overrides)
    summary = export(cfg, args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
