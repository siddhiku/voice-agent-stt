"""ASR evaluation metrics: WER/MER/WIL plus the domain-critical Entity Error Rate.

Why not just WER:
  A model that drops one digit from ``err-503`` scores ~the same WER as one that
  mis-hears a filler word -- but only one of those breaks a support call. So we
  additionally score the *entities* that matter (error codes, ticket ids,
  versions, phone numbers, SKUs) and optionally weight them inside the WER.
"""

from __future__ import annotations

import difflib
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Sequence, Tuple

from ..data.normalize import extract_entities, normalize_text

__all__ = ["AsrMetrics", "compute_asr_metrics", "entity_error_rate", "entity_counts"]


@dataclass
class AsrMetrics:
    num_utterances: int = 0
    wer: float = 0.0
    mer: float = 0.0
    wil: float = 0.0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0
    num_ref_tokens: int = 0
    entity_er: float = 0.0
    entity_precision: float = 0.0
    entity_recall: float = 0.0
    entity_f1: float = 0.0
    entity_substitutions: int = 0
    entity_deletions: int = 0
    entity_insertions: int = 0
    num_ref_entities: int = 0
    num_hyp_entities: int = 0
    entity_weighted_wer: float = 0.0
    per_type: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def _safe_normalize(texts: Sequence[str], mode: str) -> List[str]:
    return [normalize_text(t or "", mode=mode) for t in texts]


def compute_corpus_wer(refs: Sequence[str], hyps: Sequence[str]) -> Dict[str, float]:
    import jiwer

    pairs = [(r, h) for r, h in zip(refs, hyps) if r.strip() or h.strip()]
    if not pairs:
        return {"wer": 0.0, "mer": 0.0, "wil": 0.0, "substitutions": 0, "deletions": 0,
                "insertions": 0, "hits": 0}
    reference = [r for r, _ in pairs]
    hypothesis = [h for _, h in pairs]
    try:
        out = jiwer.process_words(reference, hypothesis)
        return {
            "wer": float(out.wer),
            "mer": float(out.mer),
            "wil": float(out.wil),
            "substitutions": int(out.substitutions),
            "deletions": int(out.deletions),
            "insertions": int(out.insertions),
            "hits": int(out.hits),
        }
    except Exception:
        return {"wer": float(jiwer.wer(reference, hypothesis)), "mer": float(jiwer.mer(reference, hypothesis)),
                "wil": float(jiwer.wil(reference, hypothesis)), "substitutions": 0, "deletions": 0,
                "insertions": 0, "hits": 0}


def entity_counts(text: str) -> Dict[str, int]:
    return dict(Counter(etype for _, etype in extract_entities(text)))


def entity_error_rate(
    refs: Sequence[str], hyps: Sequence[str], per_type: bool = True
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Alignment-based entity error rate.

    EER = (entity substitutions + deletions + insertions) / number of reference
    entities. 1.0 means every reference entity was missed or corrupted.
    """
    totals = Counter()
    per_type_totals: Dict[str, Counter] = {}
    tp = ref_total = hyp_total = 0

    for ref, hyp in zip(refs, hyps):
        ref_entities = extract_entities(ref)
        hyp_entities = extract_entities(hyp)
        ref_forms = [form for form, _ in ref_entities]
        hyp_forms = [form for form, _ in hyp_entities]

        ref_total += len(ref_forms)
        hyp_total += len(hyp_forms)
        ref_counter, hyp_counter = Counter(ref_forms), Counter(hyp_forms)
        tp += sum((ref_counter & hyp_counter).values())

        matcher = difflib.SequenceMatcher(a=ref_forms, b=hyp_forms, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            ref_len, hyp_len = i2 - i1, j2 - j1
            if tag == "equal":
                continue
            paired = min(ref_len, hyp_len)
            ref_types = [etype for _, etype in ref_entities[i1:i2]]
            if tag == "replace":
                sub = paired
                extra_del = max(ref_len - hyp_len, 0)
                extra_ins = max(hyp_len - ref_len, 0)
            else:
                sub = 0
                extra_del = ref_len if tag == "delete" else 0
                extra_ins = hyp_len if tag == "insert" else 0

            totals["substitutions"] += sub
            totals["deletions"] += extra_del
            totals["insertions"] += extra_ins
            if per_type:
                # only the reference entities genuinely involved in this mismatch
                for etype in ref_types[: paired + extra_del]:
                    bucket = per_type_totals.setdefault(etype, Counter({"ref": 0, "err": 0}))
                    bucket["err"] += 1

        if per_type:
            # denominator: EVERY reference entity, counted exactly once
            for _, etype in ref_entities:
                per_type_totals.setdefault(etype, Counter({"ref": 0, "err": 0}))["ref"] += 1

    ref_entities_total = max(ref_total, 1)
    errors = totals["substitutions"] + totals["deletions"] + totals["insertions"]
    precision = tp / hyp_total if hyp_total else 0.0
    recall = tp / ref_total if ref_total else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    metrics = {
        "entity_er": errors / ref_entities_total,
        "entity_substitutions": totals["substitutions"],
        "entity_deletions": totals["deletions"],
        "entity_insertions": totals["insertions"],
        "num_ref_entities": ref_total,
        "num_hyp_entities": hyp_total,
        "entity_precision": precision,
        "entity_recall": recall,
        "entity_f1": f1,
    }
    per_type_er = {
        etype: (bucket["err"] / bucket["ref"]) if bucket["ref"] else 0.0
        for etype, bucket in per_type_totals.items()
    }
    return metrics, per_type_er


def entity_weighted_wer(refs: Sequence[str], hyps: Sequence[str], entity_weight: float = 3.0) -> float:
    """WER where an error on an entity token counts ``entity_weight`` times.

    Approximation: tokens are aligned with a token-level SequenceMatcher and a
    token is treated as an entity token when it is (a substring of) an extracted
    entity form. Good enough to rank checkpoints; do not report it as a standard
    metric.
    """
    total_weight = 0.0
    errors_weight = 0.0

    for ref, hyp in zip(refs, hyps):
        ref_tokens = ref.split()
        hyp_tokens = hyp.split()
        entity_forms = [form for form, _ in extract_entities(ref)]

        def weight_of(token: str) -> float:
            compact = token.replace(" ", "")
            if not compact:
                return 1.0
            return entity_weight if any(compact in form for form in entity_forms) else 1.0

        matcher = difflib.SequenceMatcher(a=ref_tokens, b=hyp_tokens, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            ref_len, hyp_len = i2 - i1, j2 - j1
            # every reference token contributes to the denominator exactly once
            total_weight += sum(weight_of(ref_tokens[idx]) for idx in range(i1, i2))
            if tag == "equal":
                continue

            paired = min(ref_len, hyp_len)
            # substitutions: a paired ref/hyp token, weighted by the worse of the two
            for k in range(paired):
                errors_weight += max(
                    weight_of(ref_tokens[i1 + k]), weight_of(hyp_tokens[j1 + k])
                )
            # deletions: leftover reference tokens
            for k in range(paired, ref_len):
                errors_weight += weight_of(ref_tokens[i1 + k])
            # insertions: leftover hypothesis tokens
            for k in range(paired, hyp_len):
                errors_weight += weight_of(hyp_tokens[j1 + k])

    return errors_weight / total_weight if total_weight else 0.0


def compute_asr_metrics(
    refs: Sequence[str], hyps: Sequence[str], entity_weight: float = 3.0, mode: str = "wer"
) -> AsrMetrics:
    """Full metric bundle. ``refs``/``hyps`` may be raw or normalized text."""
    norm_refs = _safe_normalize(refs, mode)
    norm_hyps = _safe_normalize(hyps, mode)
    # entity scoring keeps punctuation such as "-" and "."
    ent_refs = _safe_normalize(refs, "entities")
    ent_hyps = _safe_normalize(hyps, "entities")

    word = compute_corpus_wer(norm_refs, norm_hyps)
    entity_metrics, per_type = entity_error_rate(ent_refs, ent_hyps)
    weighted = entity_weighted_wer(ent_refs, ent_hyps, entity_weight)

    return AsrMetrics(
        num_utterances=len(norm_refs),
        wer=word["wer"],
        mer=word.get("mer", 0.0),
        wil=word.get("wil", 0.0),
        substitutions=word.get("substitutions", 0),
        deletions=word.get("deletions", 0),
        insertions=word.get("insertions", 0),
        hits=word.get("hits", 0),
        num_ref_tokens=word.get("hits", 0)
        + word.get("substitutions", 0)
        + word.get("deletions", 0),
        entity_er=entity_metrics["entity_er"],
        entity_precision=entity_metrics["entity_precision"],
        entity_recall=entity_metrics["entity_recall"],
        entity_f1=entity_metrics["entity_f1"],
        entity_substitutions=entity_metrics["entity_substitutions"],
        entity_deletions=entity_metrics["entity_deletions"],
        entity_insertions=entity_metrics["entity_insertions"],
        num_ref_entities=entity_metrics["num_ref_entities"],
        num_hyp_entities=entity_metrics["num_hyp_entities"],
        entity_weighted_wer=weighted,
        per_type={k: round(v, 4) for k, v in per_type.items()},
    )
