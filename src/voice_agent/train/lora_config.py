"""LoRA wiring for Whisper-large-v3-turbo on a 16GB T4.

Memory reality check on a T4 (16GB):
  * base weights in fp16 ................ ~1.6 GB
  * LoRA (r=32) adapters + grads ........ ~0.1 GB
  * 8-bit AdamW optimizer state ......... ~0.2 GB (vs ~6.4 GB for fp32 AdamW)
  * activations (30s audio, bs=8,
    gradient checkpointing ON) .......... ~8-10 GB
  => fits, with headroom. Turning gradient checkpointing OFF, or bumping the
  batch, is what actually OOMs this setup -- not the model.
"""

from __future__ import annotations

from typing import List, Optional

from ..utils.logging import get_logger

__all__ = ["build_lora_config", "apply_lora", "prepare_model_for_lora"]

logger = get_logger("train.lora")


def build_lora_config(cfg):
    from peft import LoraConfig

    lora_cfg = cfg.get("lora", {}) or {}
    target_modules = lora_cfg.get(
        "target_modules", ["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"]
    )
    config = LoraConfig(
        r=int(lora_cfg.get("r", 32)),
        lora_alpha=int(lora_cfg.get("alpha", 64)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        target_modules=list(target_modules),
        task_type="SEQ_2_SEQ_LM",
    )
    logger.info(
        "LoRA r=%d alpha=%d dropout=%.2f targets=%s",
        config.r, config.lora_alpha, config.lora_dropout, target_modules,
    )
    return config


def prepare_model_for_lora(model, freeze_encoder: bool = False, gradient_checkpointing: bool = True):
    """Enable the pieces LoRA + gradient checkpointing require, in the right order."""
    # use_cache must be off or gradient checkpointing is silently disabled
    model.config.use_cache = False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.use_cache = False

    if freeze_encoder:
        model.model.encoder.requires_grad_(False)
        logger.info("encoder frozen (LoRA will still train its adapters)")

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        # without this, checkpointed layers produce no grads for LoRA inputs
        model.enable_input_require_grads()
        logger.info("gradient checkpointing enabled + input_require_grads set")
    return model


def apply_lora(model, cfg, freeze_encoder: bool = False, gradient_checkpointing: bool = True):
    from peft import get_peft_model

    prepare_model_for_lora(model, freeze_encoder, gradient_checkpointing)
    peft_model = get_peft_model(model, build_lora_config(cfg))
    trainable, total = peft_model.get_nb_trainable_parameters()
    logger.info(
        "trainable params: %s / %s (%.4f%%)",
        f"{trainable:,}", f"{total:,}", 100.0 * trainable / max(total, 1),
    )
    return peft_model


def lora_targets_present(model, target_modules: Optional[List[str]] = None) -> bool:
    """Sanity check that the configured module names exist in this checkpoint."""
    targets = target_modules or ["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"]
    names = {name.split(".")[-1] for name, _ in model.named_modules()}
    missing = [t for t in targets if t not in names]
    if missing:
        logger.warning("LoRA target modules not found in model: %s", missing)
        return False
    return True
