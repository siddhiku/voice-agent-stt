"""Baseline-vs-fine-tuned STT comparison on the held-out split.

    python -m voice_agent.eval.evaluate --config configs/stt_lora_whisper_turbo.yaml --which all

Reports, for each condition:
  * WER / MER / WIL              (standard, punctuation-stripped)
  * Entity Error Rate, P/R/F1    (support-domain entities: error codes, ticket ids,
                                  versions, phones, SKUs)
  * entity-weighted WER          (entities counted ``entity_token_weight`` x)
  * mean STT latency + RTF       (the number Phase 2's latency budget depends on)

The headline claim ("we beat the black box on domain accuracy") is only credible
if it is produced by this script, on your held-out data, with the same hotwords
and thresholds the live agent uses.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..config import PROJECT_ROOT, load_config
from ..data.build_dataset import configure_tokenizer_prefix, load_raw_splits
from ..eval.metrics import compute_asr_metrics
from ..stt_runtime import FasterWhisperTranscriber, SttRuntimeConfig, load_hotwords
from ..utils.audio import TARGET_SR
from ..utils.logging import get_logger, log_kv

logger = get_logger("eval.evaluate")


# --------------------------------------------------------------------------- #
# test data
# --------------------------------------------------------------------------- #
def load_eval_waveforms(cfg, max_samples: int, split_preference: Sequence[str] = ("test", "dev")):
    """Return ``(waveforms, references, sources)`` from the first non-empty split."""
    dataset = load_raw_splits(cfg)
    chosen: Optional[str] = None
    for split in split_preference:
        if split in dataset and len(dataset[split]) > 0:
            chosen = split
            break
    if chosen is None:
        raise RuntimeError("No non-empty eval split found. Run prepare.py first.")

    subset = dataset[chosen]
    if max_samples and len(subset) > max_samples:
        subset = subset.select(range(max_samples))
    logger.info("evaluating on split='%s' with %d utterances", chosen, len(subset))

    waveforms: List[np.ndarray] = []
    references: List[str] = []
    sources: List[str] = []
    for row in subset:
        audio = row["audio"]
        waveforms.append(np.asarray(audio["array"], dtype=np.float32))
        references.append(row.get("text_entities") or row["text"])
        sources.append(row.get("source", "unknown"))
    return waveforms, references, sources, chosen


# --------------------------------------------------------------------------- #
# conditions
# --------------------------------------------------------------------------- #
def transcribe_hf(
    model_dir: str,
    cfg,
    waveforms: List[np.ndarray],
    batch_size: int = 8,
    initial_prompt: Optional[str] = None,
):
    """Greedy generation with the HF checkpoint (baseline or merged).

    ``initial_prompt`` biases decoding toward the domain hotwords the same way
    faster-whisper's ``hotwords`` does, so an un-tuned baseline is not compared
    against a biased fine-tuned model. If the installed transformers build
    rejects ``prompt_ids`` we fall back to unbiased decoding with a warning
    rather than failing the run.
    """
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    model_cfg = cfg.get("model", {}) or {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if (device == "cuda" and model_cfg.get("dtype", "fp16") == "fp16") else torch.float32

    processor = WhisperProcessor.from_pretrained(str(model_dir), task=model_cfg.get("task", "transcribe"))
    configure_tokenizer_prefix(processor.tokenizer, model_cfg.get("language"), model_cfg.get("task", "transcribe"))

    model = WhisperForConditionalGeneration.from_pretrained(
        str(model_dir), torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device).eval()
    model.generation_config.forced_decoder_ids = None
    if hasattr(model.generation_config, "language"):
        model.generation_config.language = model_cfg.get("language")
    model.generation_config.suppress_tokens = []
    model.generation_config.begin_suppress_tokens = None

    max_new_tokens = int((cfg.get("train", {}) or {}).get("generation_max_length", 225))
    prompt_ids = None
    if initial_prompt:
        try:
            prompt_ids = processor.get_prompt_ids(initial_prompt, return_tensors="pt").to(device)
        except Exception as exc:  # noqa: BLE001 - any failure just means unbiased decoding
            logger.warning("could not build prompt_ids for hotword biasing (%s); decoding unbiased", exc)
    use_prompt = prompt_ids is not None

    texts: List[str] = []
    latencies: List[float] = []
    for start in range(0, len(waveforms), batch_size):
        chunk = waveforms[start : start + batch_size]
        features = processor.feature_extractor(
            chunk, sampling_rate=TARGET_SR, return_tensors="pt"
        ).input_features.to(device, dtype=dtype)
        began = time.perf_counter()
        with torch.no_grad():
            try:
                if use_prompt:
                    generated = model.generate(features, max_new_tokens=max_new_tokens, prompt_ids=prompt_ids)
                else:
                    generated = model.generate(features, max_new_tokens=max_new_tokens)
            except Exception as exc:  # noqa: BLE001
                if not use_prompt:
                    raise
                logger.warning("prompt_ids rejected by this transformers build (%s); decoding unbiased", exc)
                use_prompt = False
                began = time.perf_counter()
                generated = model.generate(features, max_new_tokens=max_new_tokens)
        elapsed_ms = (time.perf_counter() - began) * 1000.0
        batch_texts = processor.tokenizer.batch_decode(generated, skip_special_tokens=True)
        texts.extend(batch_texts)
        latencies.extend([elapsed_ms / max(len(chunk), 1)] * len(chunk))

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return texts, latencies, (device == "cuda")


def transcribe_ct2(ct2_dir: str, cfg, waveforms: List[np.ndarray], device: Optional[str] = None):
    export_cfg = cfg.get("export", {}) or {}
    use_cuda = device == "cuda" if device is not None else torch.cuda.is_available()
    config = SttRuntimeConfig(
        model_dir=str(ct2_dir),
        device="cuda" if use_cuda else "cpu",
        compute_type=export_cfg.get(
            "compute_type_gpu" if use_cuda else "compute_type_cpu",
            "int8_float16" if use_cuda else "int8",
        ),
        language=(cfg.get("model", {}) or {}).get("language"),
        beam_size=1,
        temperature=float((cfg.get("eval", {}) or {}).get("temperature", 0.0)),
        condition_on_previous_text=bool((cfg.get("eval", {}) or {}).get("condition_on_previous_text", False)),
        no_speech_threshold=float((cfg.get("eval", {}) or {}).get("no_speech_threshold", 0.6)),
        log_prob_threshold=float((cfg.get("eval", {}) or {}).get("log_prob_threshold", -1.0)),
        compression_ratio_threshold=float((cfg.get("eval", {}) or {}).get("compression_ratio_threshold", 2.4)),
        hotwords=load_hotwords(),
        initial_prompt="Technical support call. Mixed Hindi and English.",
    )
    transcriber = FasterWhisperTranscriber(config)
    results = transcriber.transcribe_batch(waveforms)
    return [r["text"] for r in results], [r["latency_ms"] for r in results], use_cuda


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def _score(name: str, refs: List[str], hyps: List[str], latencies: List[float], cfg) -> Dict[str, Any]:
    entity_weight = float((cfg.get("eval", {}) or {}).get("entity_token_weight", 3.0))
    metrics = compute_asr_metrics(refs, hyps, entity_weight=entity_weight)
    payload = metrics.as_dict()
    payload["mean_latency_ms"] = float(np.mean(latencies)) if latencies else 0.0
    payload["p50_latency_ms"] = float(np.percentile(latencies, 50)) if latencies else 0.0
    payload["p95_latency_ms"] = float(np.percentile(latencies, 95)) if latencies else 0.0
    payload["samples"] = [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps))[:50]]
    log_kv(logger, name, {
        "wer": round(payload["wer"], 4),
        "entity_er": round(payload["entity_er"], 4),
        "entity_f1": round(payload["entity_f1"], 4),
        "latency_ms": round(payload["mean_latency_ms"], 1),
    })
    return payload


def evaluate(cfg, args: argparse.Namespace) -> Dict[str, Any]:
    waveforms, refs, sources, split = load_eval_waveforms(cfg, args.max_samples)
    train_cfg = cfg.get("train", {}) or {}
    export_cfg = cfg.get("export", {}) or {}

    def _resolve(raw: str) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else PROJECT_ROOT / path

    run_dir = _resolve(train_cfg.get("output_dir", "artifacts/stt-lora-hinglish"))
    merged_dir = _resolve(export_cfg.get("merged_dir", "artifacts/stt-merged-fp16"))
    ct2_dir = _resolve(export_cfg.get("ct2_dir", "artifacts/stt-ct2-int8"))

    wanted = {"baseline", "merged", "ct2"} if args.which == "all" else {args.which}
    results: Dict[str, Any] = {}
    device_used: Dict[str, bool] = {}

    if "baseline" in wanted:
        logger.info("=== baseline: %s (un-tuned) ===", (cfg.get("model", {}) or {})["base_model"])
        hyps, lat, cuda = transcribe_hf((cfg.get("model", {}) or {})["base_model"], cfg, waveforms, args.batch_size)
        results["baseline"] = _score("baseline", refs, hyps, lat, cfg)
        device_used["baseline"] = cuda

    if "merged" in wanted:
        if not (merged_dir / "config.json").exists():
            logger.warning("merged model missing at %s; skipping (run export_stt.py)", merged_dir)
        else:
            logger.info("=== fine-tuned (merged fp16): %s ===", merged_dir)
            hyps, lat, cuda = transcribe_hf(merged_dir, cfg, waveforms, args.batch_size)
            results["merged"] = _score("merged", refs, hyps, lat, cfg)
            device_used["merged"] = cuda

    if "ct2" in wanted:
        if not ct2_dir.exists():
            logger.warning("CTranslate2 model missing at %s; skipping (run export_stt.py)", ct2_dir)
        else:
            logger.info("=== fine-tuned (CTranslate2 quantized): %s ===", ct2_dir)
            hyps, lat, cuda = transcribe_ct2(str(ct2_dir), cfg, waveforms)
            results["ct2"] = _score("ct2", refs, hyps, lat, cfg)
            device_used["ct2"] = cuda

    report: Dict[str, Any] = {
        "split": split,
        "num_utterances": len(refs),
        "sources": {s: sources.count(s) for s in sorted(set(sources))},
        "device_cuda": device_used,
        "conditions": results,
    }
    if "baseline" in results:
        base = results["baseline"]
        for name, payload in results.items():
            if name == "baseline":
                continue
            payload["delta_vs_baseline"] = {
                "wer_absolute": payload["wer"] - base["wer"],
                "wer_relative": (payload["wer"] - base["wer"]) / base["wer"] if base["wer"] else 0.0,
                "entity_er_absolute": payload["entity_er"] - base["entity_er"],
                "entity_f1_absolute": payload["entity_f1"] - base["entity_f1"],
                "latency_ms_absolute": payload["mean_latency_ms"] - base["mean_latency_ms"],
            }

    out_path = Path(args.out) if args.out else run_dir / "eval_comparison.json"
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("wrote %s", out_path)
    report["_report_path"] = str(out_path)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare baseline vs LoRA-tuned vs quantized STT.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--which", choices=["baseline", "merged", "ct2", "all"], default="all")
    parser.add_argument("--max-samples", type=int, default=200, help="0 = all")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    report = evaluate(cfg, args)
    printable = {
        name: {k: v for k, v in payload.items() if k not in {"samples", "per_type"}}
        for name, payload in report["conditions"].items()
    }
    print(json.dumps(printable, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
