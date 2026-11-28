"""Head-to-head STT benchmark: our fine-tuned model vs ElevenLabs Scribe.

    python -m voice_agent.eval.domain_set --all          # -> eval_manifest.jsonl
    python -m voice_agent.eval.benchmark --config configs/benchmark.yaml

Why a separate harness from ``evaluate.py``
    ``evaluate.py`` compares our own checkpoints on the *training* corpus. That
    cannot substantiate a claim about a commercial black box: different vendor,
    different audio, different reference transcriptions. This harness runs every
    system over the *same* scripted domain recordings (``domain_set.py``) and
    scores them with the *same* rules, so the comparison is apples-to-apples.

Fairness rules (applied identically to every system)
    1. Same audio, same decoding-intent. Both our models and Scribe get the
       domain hotwords -- our models as a decoder prompt / faster-whisper
       ``hotwords``, Scribe as ``keyterms``.
    2. Same reference. Hinglish is legitimately written in Devanagari or Latin;
       we pick the best-matching variant *per utterance* for whichever system is
       being scored. Because the choice depends only on that system's own
       hypothesis, it cannot favour ours.
    3. Same metrics. WER / Entity Error Rate / entity-weighted WER from
       ``eval.metrics``, reported overall, per category, and split English vs
       Hinglish (the anti-forgetting check).

What this does NOT claim
    We do not expect to win general-English WER -- Scribe is top-tier there. The
    claim this harness can substantiate is narrower and factual: *on this domain
    and accent, at zero marginal cost, our model makes fewer entity errors.*
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import PROJECT_ROOT, Config, load_config
from ..eval.metrics import compute_asr_metrics
from ..utils.logging import get_logger, log_kv

# Heavy/runtime-only dependencies (torch, soundfile, faster-whisper) are imported
# inside the functions that need them, so the scoring core -- manifest loading,
# alt-variant selection, keyterm sanitising -- stays importable on a bare image.

logger = get_logger("eval.benchmark")

__all__ = ["run_benchmark", "main"]

REPORT_KEYS = (
    "num_utterances",
    "wer",
    "mer",
    "wil",
    "entity_er",
    "entity_precision",
    "entity_recall",
    "entity_f1",
    "entity_weighted_wer",
    "num_ref_entities",
    "num_hyp_entities",
    "per_type",
)

# Keyterm characters the ElevenLabs API rejects outright.
_KEYTERM_BAD_CHARS = frozenset("<>{}[]\\")


class ConditionUnavailable(RuntimeError):
    """Raised when a condition cannot run (missing model, model unset... )."""


# --------------------------------------------------------------------------- #
# manifest
# --------------------------------------------------------------------------- #
@dataclass
class Utterance:
    id: str
    audio: Path
    variants: List[str]          # [text, *alt]
    category: str
    lang: str
    duration_s: float = 0.0


def _resolve(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_manifest(path: str | Path) -> List[Utterance]:
    resolved = _resolve(path)
    if not resolved.exists():
        raise SystemExit(
            f"manifest not found: {resolved}\n"
            "Record the domain set and build it first:\n"
            "  python -m voice_agent.eval.domain_set --build-sheet\n"
            "  <record data/domain/audio/<id>.wav>\n"
            "  python -m voice_agent.eval.domain_set --assemble"
        )

    utterances: List[Utterance] = []
    for line in resolved.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        variants = [row["text"], *[a for a in (row.get("alt") or []) if a]]
        audio = _resolve(row["audio"])
        if not audio.exists():
            logger.warning("audio missing for %s (%s); skipping", row.get("id"), audio)
            continue
        utterances.append(
            Utterance(
                id=str(row.get("id")),
                audio=audio,
                variants=variants,
                category=str(row.get("category", "uncategorised")),
                lang=str(row.get("lang", "unknown")),
            )
        )
    if not utterances:
        raise SystemExit(f"no usable utterances in {resolved}")
    return utterances


def load_audio(utterances: Sequence[Utterance]) -> List[np.ndarray]:
    from ..utils.audio import duration_seconds, load_audio_file

    waveforms: List[np.ndarray] = []
    for utt in utterances:
        wav = load_audio_file(utt.audio)
        utt.duration_s = duration_seconds(wav)
        waveforms.append(wav.detach().cpu().numpy().astype(np.float32))
    return waveforms


# --------------------------------------------------------------------------- #
# alt-variant best-match scoring
# --------------------------------------------------------------------------- #
def best_variant(variants: Sequence[str], hyp: str) -> str:
    """Pick the reference variant closest to ``hyp`` (lower is better).

    Ranking scalar is ``wer + entity_er`` so a variant is preferred both for
    overall closeness and for getting the domain entities right -- the two
    things a support call depends on.
    """
    best, best_score = variants[0], None
    for candidate in variants:
        metrics = compute_asr_metrics([candidate], [hyp])
        score = metrics.wer + metrics.entity_er
        if best_score is None or score < best_score:
            best, best_score = candidate, score
    return best


def resolve_references(variants_list: Sequence[Sequence[str]], hyps: Sequence[str]) -> List[str]:
    return [best_variant(v, h) for v, h in zip(variants_list, hyps)]


def _metrics_subset(
    idxs: Sequence[int], refs: Sequence[str], hyps: Sequence[str], entity_weight: float
) -> Optional[Dict[str, Any]]:
    if not idxs:
        return None
    metrics = compute_asr_metrics(
        [refs[i] for i in idxs], [hyps[i] for i in idxs], entity_weight=entity_weight
    ).as_dict()
    return {k: metrics[k] for k in REPORT_KEYS}


# --------------------------------------------------------------------------- #
# per-condition runners
# --------------------------------------------------------------------------- #
@dataclass
class ConditionResult:
    name: str
    label: str
    texts: List[str]
    latencies_ms: List[float]
    cost_per_hour_usd: float
    notes: str = ""
    device_cuda: Optional[bool] = None


def _hotword_prompt() -> str:
    from ..stt_runtime import load_hotwords

    words = load_hotwords()
    return ", ".join(words) if words else ""


def run_baseline(base: Config, waveforms: List[np.ndarray], cfg: Config) -> ConditionResult:
    from .evaluate import transcribe_hf

    model_id = (base.get("model", {}) or {})["base_model"]
    texts, latencies, cuda = transcribe_hf(
        model_id,
        base,
        waveforms,
        batch_size=int(cfg.get("batch_size", 8)),
        initial_prompt=_hotword_prompt(),
    )
    return ConditionResult(
        name="baseline",
        label=f"{model_id} (un-tuned, hotword-biased)",
        texts=texts,
        latencies_ms=latencies,
        cost_per_hour_usd=0.0,
        notes="Un-tuned base model. Uses the same hotword biasing our models get, "
        "so this is the fair reference for what fine-tuning added.",
        device_cuda=cuda,
    )


def run_ours_merged(base: Config, waveforms: List[np.ndarray], cfg: Config) -> ConditionResult:
    from .evaluate import transcribe_hf

    merged_dir = _resolve((base.get("export", {}) or {}).get("merged_dir", "artifacts/stt-merged-fp16"))
    if not (merged_dir / "config.json").exists():
        raise ConditionUnavailable(f"merged model missing at {merged_dir} (run export_stt.py)")
    texts, latencies, cuda = transcribe_hf(
        str(merged_dir),
        base,
        waveforms,
        batch_size=int(cfg.get("batch_size", 8)),
        initial_prompt=_hotword_prompt(),
    )
    return ConditionResult(
        name="ours-merged",
        label="Ours (LoRA merged fp16, hotword-biased)",
        texts=texts,
        latencies_ms=latencies,
        cost_per_hour_usd=0.0,
        notes="Fine-tuned weights. Hosted on a free T4/Colab tier, so marginal cost is $0.",
        device_cuda=cuda,
    )


def run_ours_ct2(base: Config, waveforms: List[np.ndarray], cfg: Config) -> ConditionResult:
    from .evaluate import transcribe_ct2

    ct2_dir = _resolve((base.get("export", {}) or {}).get("ct2_dir", "artifacts/stt-ct2-int8"))
    if not ct2_dir.exists():
        raise ConditionUnavailable(f"CTranslate2 model missing at {ct2_dir} (run export_stt.py)")
    texts, latencies, cuda = transcribe_ct2(str(ct2_dir), base, waveforms)
    return ConditionResult(
        name="ours-ct2",
        label="Ours (CTranslate2 INT8, faster-whisper)",
        texts=texts,
        latencies_ms=latencies,
        cost_per_hour_usd=0.0,
        notes="What Phase 2 actually serves. Latency here is single-utterance batch inference.",
        device_cuda=cuda,
    )


def _sanitize_keyterms(words: Sequence[str], limit: int) -> List[str]:
    out: List[str] = []
    seen = set()
    for word in words:
        term = " ".join(str(word).split())
        if not term or len(term) > 50 or len(term.split()) > 5:
            continue
        if any(ch in _KEYTERM_BAD_CHARS for ch in term):
            continue
        key = term.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(term)
        if len(out) >= limit:
            break
    return out


def run_elevenlabs(
    base: Config, waveforms: List[np.ndarray], cfg: Config, opts: Config
) -> ConditionResult:
    import requests  # imported lazily so the harness imports without it installed
    from ..stt_runtime import load_hotwords
    from ..utils.audio import encode_wav_bytes

    api_key = os.environ.get(str(opts.get("api_key_env", "ELEVENLABS_API_KEY")), "").strip()
    if not api_key:
        raise ConditionUnavailable(
            f"set {opts.get('api_key_env', 'ELEVENLABS_API_KEY')} in the environment to benchmark ElevenLabs"
        )

    keyterms = (
        _sanitize_keyterms(load_hotwords(opts.get("hotwords")), int(opts.get("keyterms_limit", 100)))
        if opts.get("keyterms", True)
        else []
    )
    endpoint = str(opts.get("endpoint", "https://api.elevenlabs.io/v1/speech-to-text"))
    model_id = str(opts.get("model_id", "scribe_v3"))
    timeout = float(opts.get("timeout_s", 120))

    extra: Dict[str, Any] = {"model_id": model_id}
    if opts.get("language_code"):
        extra["language_code"] = opts.get("language_code")
    if opts.get("additional_language_codes"):
        extra["additional_language_codes"] = list(opts.get("additional_language_codes"))
    if opts.get("entity_detection"):
        extra["entity_detection"] = "all"

    session = requests.Session()
    headers = {"xi-api-key": api_key}
    texts: List[str] = []
    latencies: List[float] = []

    for wav in waveforms:
        # multipart: `requests` repeats a key when `files` is a list of tuples,
        # which is how the API expects the `keyterms` array.
        parts: List[Tuple[str, Any]] = [("file", ("audio.wav", encode_wav_bytes(wav), "audio/wav"))]
        for key, value in extra.items():
            if isinstance(value, (list, tuple)):
                parts += [(key, (None, str(item))) for item in value]
            else:
                parts.append((key, (None, str(value))))
        parts += [("keyterms", (None, term)) for term in keyterms]

        began = time.perf_counter()
        response = session.post(endpoint, headers=headers, files=parts, timeout=timeout)
        elapsed_ms = (time.perf_counter() - began) * 1000.0
        if response.status_code >= 400:
            raise ConditionUnavailable(
                f"ElevenLabs HTTP {response.status_code}: {response.text[:300]}"
            )
        payload = response.json()
        texts.append(str(payload.get("text", "")).strip())
        latencies.append(elapsed_ms)

    note = (
        f"model_id={model_id}; "
        f"{len(keyterms)} keyterms sent"
        if keyterms
        else f"model_id={model_id}; keyterms disabled"
    )
    note += (
        ". Latency is network-bound round-trip (batch endpoint), not their realtime "
        "streaming path -- treat it as an upper bound, not a like-for-like RTF."
    )
    return ConditionResult(
        name="elevenlabs",
        label=f"ElevenLabs Scribe ({model_id})",
        texts=texts,
        latencies_ms=latencies,
        cost_per_hour_usd=float(opts.get("cost_per_hour_usd", 0.0)),
        notes=note,
        device_cuda=None,
    )


# --------------------------------------------------------------------------- #
# scoring + report
# --------------------------------------------------------------------------- #
def _latency_row(latencies: Sequence[float]) -> Dict[str, float]:
    if not latencies:
        return {"mean_latency_ms": 0.0, "p50_latency_ms": 0.0, "p95_latency_ms": 0.0}
    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "mean_latency_ms": float(arr.mean()),
        "p50_latency_ms": float(np.percentile(arr, 50)),
        "p95_latency_ms": float(np.percentile(arr, 95)),
    }


def score_condition(
    result: ConditionResult,
    utterances: Sequence[Utterance],
    entity_weight: float,
    english_category: str,
) -> Dict[str, Any]:
    variants = [u.variants for u in utterances]
    hyps = result.texts
    if len(hyps) != len(utterances):
        raise RuntimeError(
            f"condition {result.name}: got {len(hyps)} hypotheses for {len(utterances)} utterances"
        )
    refs = resolve_references(variants, hyps)
    n = len(utterances)

    overall = _metrics_subset(range(n), refs, hyps, entity_weight) or {}
    overall.update(_latency_row(result.latencies_ms))

    english_idx = [i for i, u in enumerate(utterances) if u.category == english_category]
    hinglish_idx = [i for i, u in enumerate(utterances) if u.category != english_category]

    by_category: Dict[str, Any] = {}
    for category in sorted({u.category for u in utterances}):
        idxs = [i for i, u in enumerate(utterances) if u.category == category]
        by_category[category] = _metrics_subset(idxs, refs, hyps, entity_weight)

    total_seconds = float(sum(u.duration_s for u in utterances))
    cost_per_1k = (total_seconds / 3600.0) * result.cost_per_hour_usd * (1000.0 / max(n, 1))
    if result.cost_per_hour_usd > 0 and total_seconds > 0:
        # keyterms add a 20% surcharge on the API side; keep the number honest.
        if "keyterms" in result.notes and "disabled" not in result.notes:
            cost_per_1k *= 1.2

    resolved_variant_counts: Dict[str, int] = {}
    for utt, ref in zip(utterances, refs):
        key = "primary" if ref == utt.variants[0] else f"alt:{utt.variants.index(ref)}"
        resolved_variant_counts[key] = resolved_variant_counts.get(key, 0) + 1

    return {
        "name": result.name,
        "label": result.label,
        "available": True,
        "device_cuda": result.device_cuda,
        "cost_per_hour_usd": result.cost_per_hour_usd,
        "cost_per_1k_utterances_usd": round(cost_per_1k, 4),
        "notes": result.notes,
        "overall": overall,
        "by_group": {
            "english": _metrics_subset(english_idx, refs, hyps, entity_weight),
            "hinglish": _metrics_subset(hinglish_idx, refs, hyps, entity_weight),
        },
        "by_category": by_category,
        "reference_variant_usage": resolved_variant_counts,
        "samples": [
            {"id": u.id, "ref": r, "hyp": h}
            for u, r, h in list(zip(utterances, refs, hyps))[:50]
        ],
    }


def _skipped(name: str, label: str, reason: str) -> Dict[str, Any]:
    return {"name": name, "label": label, "available": False, "reason": reason}


def _headline(
    conditions: Dict[str, Any], english_category: str
) -> Optional[Dict[str, Any]]:
    ours = [c for c in ("ours-ct2", "ours-merged") if conditions.get(c, {}).get("available")]
    if not ours or not conditions.get("elevenlabs", {}).get("available"):
        return None
    ours_name = ours[0]
    eleven = conditions["elevenlabs"]["by_group"]["hinglish"]
    our_hinglish = conditions[ours_name]["by_group"]["hinglish"]
    if not (eleven and our_hinglish):
        return None
    return {
        "ours_condition": ours_name,
        "vs": "elevenlabs",
        "group": "hinglish",
        "hinglish_wer_ours": our_hinglish["wer"],
        "hinglish_wer_elevenlabs": eleven["wer"],
        "hinglish_eer_ours": our_hinglish["entity_er"],
        "hinglish_eer_elevenlabs": eleven["entity_er"],
        "hinglish_entity_f1_ours": our_hinglish["entity_f1"],
        "hinglish_entity_f1_elevenlabs": eleven["entity_f1"],
        "cost_per_1k_ours_usd": conditions[ours_name]["cost_per_1k_utterances_usd"],
        "cost_per_1k_elevenlabs_usd": conditions["elevenlabs"]["cost_per_1k_utterances_usd"],
    }


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run_benchmark(cfg: Config, args: argparse.Namespace) -> Dict[str, Any]:
    base = load_config(cfg.get("base_config", "configs/stt_lora_whisper_turbo.yaml"))
    scoring = cfg.get("scoring", {}) or {}
    entity_weight = float(scoring.get("entity_token_weight", 3.0))
    english_category = str(scoring.get("english_category", "english"))
    conditions_cfg = cfg.get("conditions", {}) or {}

    wanted = set(args.conditions.split(",")) if args.conditions else None

    def wanted_now(name: str) -> bool:
        return (wanted is None or name in wanted) and bool((conditions_cfg.get(name, {}) or {}).get("enabled", True))

    utterances = load_manifest(cfg.get("manifest", "data/domain/eval_manifest.jsonl"))
    if args.max_samples:
        utterances = utterances[: args.max_samples]
    logger.info("benchmarking %d utterances", len(utterances))
    waveforms = load_audio(utterances)

    runners = {
        "baseline": lambda: run_baseline(base, waveforms, cfg),
        "ours-merged": lambda: run_ours_merged(base, waveforms, cfg),
        "ours-ct2": lambda: run_ours_ct2(base, waveforms, cfg),
        "elevenlabs": lambda: run_elevenlabs(base, waveforms, cfg, conditions_cfg.get("elevenlabs", {}) or {}),
        "wispr-flow": lambda: (_ for _ in ()).throw(
            ConditionUnavailable(
                "Wispr Flow's Voice Interface API is approval-only and not open to new "
                "partners, so it cannot be benchmarked programmatically. If you have "
                "access, run the same recordings through it and score with eval.metrics."
            )
        ),
    }
    order = ["baseline", "ours-merged", "ours-ct2", "elevenlabs", "wispr-flow"]

    conditions: Dict[str, Any] = {}
    for name in order:
        opts = conditions_cfg.get(name, {}) or {}
        if not wanted_now(name):
            continue
        label = str(opts.get("label", name))
        logger.info("=== %s: %s ===", name, label)
        try:
            result = runners[name]()
        except ConditionUnavailable as exc:
            logger.warning("%s unavailable: %s", name, exc)
            conditions[name] = _skipped(name, label, str(exc))
            continue
        scored = score_condition(result, utterances, entity_weight, english_category)
        conditions[name] = scored
        log_kv(
            logger,
            name,
            {
                "wer": round(scored["overall"]["wer"], 4),
                "entity_er": round(scored["overall"]["entity_er"], 4),
                "entity_f1": round(scored["overall"]["entity_f1"], 4),
                "cost_per_1k_usd": scored["cost_per_1k_utterances_usd"],
            },
        )

    report: Dict[str, Any] = {
        "manifest": str(cfg.get("manifest", "data/domain/eval_manifest.jsonl")),
        "num_utterances": len(utterances),
        "audio_minutes": round(float(sum(u.duration_s for u in utterances)) / 60.0, 2),
        "categories": {
            c: sum(1 for u in utterances if u.category == c)
            for c in sorted({u.category for u in utterances})
        },
        "scoring": {
            "entity_token_weight": entity_weight,
            "english_category": english_category,
            "reference_variant_rule": "best of [text, *alt] per utterance, ranked by wer + entity_er",
        },
        "conditions": conditions,
    }

    headline = _headline(conditions, english_category)
    if headline:
        report["headline"] = headline

    out_path = Path(args.out) if args.out else Path(str(cfg.get("output", "artifacts/benchmark_report.json")))
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("wrote %s", out_path)
    report["_report_path"] = str(out_path)
    return report


def _print_table(report: Dict[str, Any]) -> None:
    header = f"{'condition':<14}{'WER':>8}{'EER':>8}{'F1':>8}{'WER-hi':>9}{'EER-hi':>9}{'WER-en':>9}{'lat_ms':>9}{'$/1k':>9}"
    print("\n" + header)
    print("-" * len(header))
    for name, payload in report["conditions"].items():
        if not payload.get("available"):
            print(f"{name:<14}{'(skipped: ' + payload.get('reason', '')[:40] + ')':>60}")
            continue
        overall = payload["overall"]
        hinglish = payload["by_group"].get("hinglish") or {}
        english = payload["by_group"].get("english") or {}
        print(
            f"{name:<14}"
            f"{overall['wer']:>8.3f}"
            f"{overall['entity_er']:>8.3f}"
            f"{overall['entity_f1']:>8.3f}"
            f"{hinglish.get('wer', float('nan')):>9.3f}"
            f"{hinglish.get('entity_er', float('nan')):>9.3f}"
            f"{english.get('wer', float('nan')):>9.3f}"
            f"{overall['mean_latency_ms']:>9.1f}"
            f"{payload['cost_per_1k_utterances_usd']:>9.3f}"
        )
    headline = report.get("headline")
    if headline:
        print(
            f"\nheadline (Hinglish, {headline['ours_condition']} vs elevenlabs): "
            f"EER {headline['hinglish_eer_ours']:.3f} vs {headline['hinglish_eer_elevenlabs']:.3f}, "
            f"WER {headline['hinglish_wer_ours']:.3f} vs {headline['hinglish_wer_elevenlabs']:.3f}, "
            f"$/1k {headline['cost_per_1k_ours_usd']:.3f} vs {headline['cost_per_1k_elevenlabs_usd']:.3f}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Head-to-head STT benchmark (ours vs commercial STT).")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--out", default=None)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = all")
    parser.add_argument(
        "--conditions",
        default=None,
        help="comma-separated subset, e.g. 'elevenlabs,baseline' (default: all enabled)",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    report = run_benchmark(cfg, args)
    _print_table(report)
    print(f"\nfull report: {report['_report_path']}")


if __name__ == "__main__":
    main()
