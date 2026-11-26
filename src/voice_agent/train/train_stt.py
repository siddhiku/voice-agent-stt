"""Phase 1 training entry point: LoRA fine-tuning of whisper-large-v3-turbo.

Usage
-----
    # 1) SMOKE TEST first -- proves the whole chain works in ~5 minutes
    python -m voice_agent.train.train_stt \
        --config configs/stt_lora_whisper_turbo.yaml --smoke

    # 2) Real run
    python -m voice_agent.train.train_stt --config configs/stt_lora_whisper_turbo.yaml

Outputs
-------
    artifacts/<run>/                     # checkpoints + tensorboard
    artifacts/<run>/final-adapter/       # the LoRA adapter to hand to export_stt.py
    artifacts/<run>/eval_report.json     # WER + Entity Error Rate, dev and test
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import PROJECT_ROOT, load_config
from ..data.build_dataset import build_train_dataset, configure_tokenizer_prefix
from ..data.normalize import normalize_text
from ..eval.metrics import compute_asr_metrics
from ..utils.logging import get_logger, log_kv

logger = get_logger("train.train_stt")


# --------------------------------------------------------------------------- #
# model / processor
# --------------------------------------------------------------------------- #
def load_processor(cfg):
    from transformers import WhisperProcessor

    model_cfg = cfg.get("model", {}) or {}
    kwargs: Dict[str, Any] = {"task": model_cfg.get("task", "transcribe")}
    if model_cfg.get("language"):
        kwargs["language"] = model_cfg["language"]
    processor = WhisperProcessor.from_pretrained(model_cfg["base_model"], **kwargs)
    configure_tokenizer_prefix(
        processor.tokenizer, model_cfg.get("language"), model_cfg.get("task", "transcribe")
    )
    return processor


def load_model(cfg):
    import torch
    from transformers import WhisperForConditionalGeneration

    model_cfg = cfg.get("model", {}) or {}
    model = WhisperForConditionalGeneration.from_pretrained(
        model_cfg["base_model"],
        attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
        torch_dtype=torch.float16 if model_cfg.get("dtype", "fp16") == "fp16" else torch.float32,
    )

    if not model_cfg.get("language"):
        # Language-agnostic decoding: mandatory for Hinglish. Without this Whisper
        # is pinned to <|en|> and will translate/romanize Hindi away.
        model.generation_config.forced_decoder_ids = None
        model.config.forced_decoder_ids = None
        model.generation_config.language = None
        model.generation_config.task = None
        model.generation_config.suppress_tokens = []
        model.generation_config.begin_suppress_tokens = None
        model.config.suppress_tokens = []
        logger.info("multilingual decoding enabled (no forced language/task tokens)")

    return model


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def preprocess_logits_for_metrics(logits, labels):
    """Argmax on the fly -- otherwise eval logits blow up T4 memory."""
    import torch

    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def build_compute_metrics(processor, cfg):
    import numpy as np

    entity_weight = float((cfg.get("eval", {}) or {}).get("entity_token_weight", 3.0))
    tokenizer = processor.tokenizer

    def _compute(pred) -> Dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids = np.where(label_ids == -100, tokenizer.pad_token_id, label_ids)

        hyp_raw = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        ref_raw = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        metrics = compute_asr_metrics(ref_raw, hyp_raw, entity_weight=entity_weight)
        out = metrics.as_dict()
        out.pop("per_type", None)  # Trainer wants scalars only
        log_kv(logger, "eval", {"wer": round(out["wer"], 4), "eer": round(out["entity_er"], 4)})
        return out

    return _compute


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def _training_arguments_kwargs(cfg, run_dir: Path, smoke: bool) -> Dict[str, Any]:
    train_cfg = cfg.get("train", {}) or {}
    kwargs: Dict[str, Any] = {
        "output_dir": str(run_dir),
        "per_device_train_batch_size": int(train_cfg.get("per_device_train_batch_size", 8)),
        "per_device_eval_batch_size": int(train_cfg.get("per_device_eval_batch_size", 8)),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 4)),
        "learning_rate": float(train_cfg.get("learning_rate", 1e-3)),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.05)),
        "num_train_epochs": float(train_cfg.get("num_train_epochs", 3)),
        "max_steps": int(train_cfg.get("max_steps", -1)),
        "lr_scheduler_type": train_cfg.get("lr_scheduler_type", "linear"),
        "fp16": bool(train_cfg.get("fp16", True)),
        "bf16": bool(train_cfg.get("bf16", False)),
        "optim": train_cfg.get("optim", "adamw_bnb_8bit"),
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", True)),
        "save_steps": int(train_cfg.get("save_steps", 200)),
        "eval_steps": int(train_cfg.get("eval_steps", 200)),
        "logging_steps": int(train_cfg.get("logging_steps", 25)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 2)),
        "predict_with_generate": bool(train_cfg.get("predict_with_generate", True)),
        "generation_max_length": int(train_cfg.get("generation_max_length", 225)),
        "metric_for_best_model": train_cfg.get("metric_for_best_model", "wer"),
        "greater_is_better": bool(train_cfg.get("greater_is_better", False)),
        "load_best_model_at_end": bool(train_cfg.get("load_best_model_at_end", True)),
        "dataloader_num_workers": int(train_cfg.get("dataloader_num_workers", 2)),
        "report_to": list(train_cfg.get("report_to", ["tensorboard"])),
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "seed": int(cfg.get("seed", 42)),
        "fp16_full_eval": False,
    }
    if smoke:
        kwargs.update(
            {
                "max_steps": 20,
                "save_steps": 20,
                "eval_steps": 20,
                "logging_steps": 5,
                "num_train_epochs": 1,
                "load_best_model_at_end": False,
            }
        )
    return kwargs


def _make_training_args(kwargs: Dict[str, Any]):
    from transformers import Seq2SeqTrainingArguments

    # `evaluation_strategy` was renamed to `eval_strategy` in transformers>=4.46
    for key in ("eval_strategy", "evaluation_strategy"):
        try:
            return Seq2SeqTrainingArguments(**{**kwargs, key: "steps"})
        except TypeError as exc:
            if "unexpected keyword argument" not in str(exc):
                raise
    raise RuntimeError("Could not build Seq2SeqTrainingArguments for this transformers version")


def train(cfg, args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    from transformers import Seq2SeqTrainer

    torch.manual_seed(int(cfg.get("seed", 42)))
    run_dir = Path(cfg.get("train", {}).get("output_dir", "artifacts/stt-lora-hinglish"))
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    processor = load_processor(cfg)
    model = load_model(cfg)

    model_cfg = cfg.get("model", {}) or {}
    model = _apply_lora(model, cfg, freeze_encoder=bool(model_cfg.get("freeze_encoder", False)))
    model.print_trainable_parameters()

    dataset, collator = build_train_dataset(
        processor, cfg, max_dev_samples=args.max_dev_samples or (32 if args.smoke else None)
    )

    metrics_fn = build_compute_metrics(processor, cfg)
    training_args = _make_training_args(_training_arguments_kwargs(cfg, run_dir, args.smoke))
    log_kv(logger, "training_args", {"output_dir": str(run_dir), "max_steps": training_args.max_steps,
                                     "fp16": training_args.fp16, "optim": training_args.optim})

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["dev"],
        data_collator=collator,
        compute_metrics=metrics_fn,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        tokenizer=processor.feature_extractor,
        callbacks=[gpu_memory_callback()],
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)

    adapter_dir = run_dir / "final-adapter"
    trainer.save_model(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    logger.info("saved LoRA adapter -> %s", adapter_dir)

    hub_model_id = (cfg.get("train", {}) or {}).get("hub_model_id")
    if hub_model_id:
        try:
            trainer.push_to_hub(commit_message="LoRA Hinglish tech-support STT")
        except Exception as exc:  # never fail a completed run over an upload
            logger.warning("push_to_hub failed: %s", exc)

    report = evaluate_splits(trainer, processor, dataset, cfg, splits=("dev", "test"))
    report["trainer_metrics"] = trainer.state.log_history[-1] if trainer.state.log_history else {}
    report_path = run_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("wrote %s", report_path)
    return report


def _apply_lora(model, cfg, freeze_encoder: bool):
    from .lora_config import apply_lora, lora_targets_present

    lora_targets_present(model, (cfg.get("lora", {}) or {}).get("target_modules"))
    return apply_lora(
        model,
        cfg,
        freeze_encoder=freeze_encoder,
        gradient_checkpointing=bool((cfg.get("train", {}) or {}).get("gradient_checkpointing", True)),
    )


def evaluate_splits(trainer, processor, dataset, cfg, splits=("dev", "test")) -> Dict[str, Any]:
    """Run generation on held-out splits and score WER + Entity Error Rate."""
    import numpy as np

    from ..eval.metrics import compute_asr_metrics

    tokenizer = processor.tokenizer
    entity_weight = float((cfg.get("eval", {}) or {}).get("entity_token_weight", 3.0))
    report: Dict[str, Any] = {}

    for split in splits:
        if split not in dataset or len(dataset[split]) == 0:
            logger.warning("split '%s' is empty; skipping", split)
            continue
        predictions = trainer.predict(dataset[split], metric_key_prefix=split)
        label_ids = np.where(predictions.label_ids == -100, tokenizer.pad_token_id, predictions.label_ids)
        hyps = tokenizer.batch_decode(predictions.predictions, skip_special_tokens=True)
        refs = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        metrics = compute_asr_metrics(refs, hyps, entity_weight=entity_weight)
        entry = metrics.as_dict()
        entry["samples"] = [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps))[:50]]
        report[split] = entry
        log_kv(
            logger,
            f"{split}_report",
            {"wer": round(metrics.wer, 4), "eer": round(metrics.entity_er, 4),
             "entity_f1": round(metrics.entity_f1, 4)},
        )
    return report


def gpu_memory_callback():
    """Build a TrainerCallback that logs peak VRAM on every log step."""
    from transformers import TrainerCallback

    class GpuMemoryCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: D102
            try:
                import torch

                if torch.cuda.is_available():
                    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    logger.info("step=%s peak_vram=%.2fGB", state.global_step, peak_gb)
            except Exception:  # never let telemetry break a run
                pass

    return GpuMemoryCallback()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LoRA fine-tune Whisper for Hinglish tech support.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--smoke", action="store_true", help="20 steps, tiny dev set -- validates the chain")
    parser.add_argument("--max-dev-samples", type=int, default=None)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    return parser


def main(argv: Optional[list] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cfg = load_config(args.config, args.overrides)
    report = train(cfg, args)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in report.items()
                      if isinstance(v, dict)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
