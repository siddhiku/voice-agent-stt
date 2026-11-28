#!/usr/bin/env python3
"""Off-GPU health check for the voice_agent package.

Verifies only what does NOT need a GPU or the heavy ML stack -- text
normalization, domain-entity extraction, code-switch detection and the
entity-error-rate metrics. Runs in about a second on plain CPython.

    python scripts/smoke_check.py

Exit code 0 = healthy, 1 = a regression. The heavy stages (streaming data prep,
LoRA fine-tuning, INT8 export) need a GPU -- run those on Kaggle/Colab via
notebooks/01_phase1_stt_finetune_kaggle.ipynb.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_agent.data.normalize import (  # noqa: E402
    classify_script,
    extract_entities,
    normalize_text,
)
from voice_agent.eval.metrics import entity_error_rate, entity_weighted_wer  # noqa: E402

_results: list[tuple[str, bool, object]] = []


def check(name: str, cond: object, got: object = "") -> None:
    _results.append((name, bool(cond), got))


def run_checks() -> None:
    # --- Devanagari integrity: matras are Unicode marks, not alnum ---
    n = normalize_text("सर, आपका ticket ठीक से process हो रहा है", "wer")
    check("Devanagari matras preserved", "ठीक" in n, n)

    # --- entities keep their separators in 'entities' mode ---
    e = normalize_text("error err-503 on ts-8891 build v2.4.1 code 0x80070005", "entities")
    check("entities kept intact", all(x in e for x in ("err-503", "ts-8891", "v2.4.1", "0x80070005")), e)

    # --- digit runs must NOT be collapsed (hex codes) ---
    w = normalize_text("code 0x80070005", "wer")
    check("hex not digit-collapsed", "0x80070005" in w, w)

    # --- letter elongation IS collapsed ---
    check("letter elongation collapsed", normalize_text("helooo", "wer") == "heloo")

    # --- entity typing + pattern priority ---
    ents = dict(extract_entities("ticket ts-8891 err-503 v2.4.1 0x80070005 call 9876543210"))
    check("ts-8891 -> ticket_id", ents.get("ts-8891") == "ticket_id", ents)
    check("err-503 -> error_code", ents.get("err-503") == "error_code", ents)
    check("v2.4.1 -> version", ents.get("v2.4.1") == "version", ents)
    check("0x80070005 -> hex_code", ents.get("0x80070005") == "hex_code", ents)
    check("phone detected", ents.get("9876543210") == "phone", ents)

    # --- code-switch detection ---
    check("script=mixed", classify_script("सर please check my ticket") == "mixed")
    check("script=devanagari", classify_script("सर आपका टिकट") == "devanagari")
    check("script=latin", classify_script("please check my ticket") == "latin")

    # --- entity metrics (no jiwer required) ---
    m, _ = entity_error_rate(["error err-503 on ts-8891"], ["error err-503 on ts-8891"])
    check("EER perfect == 0.0", m["entity_er"] == 0.0, m)
    m2, _ = entity_error_rate(["error err-503"], ["error err-504"])
    check("EER all-wrong == 1.0", abs(m2["entity_er"] - 1.0) < 1e-9, m2)
    check("entity-weighted WER perfect == 0", entity_weighted_wer(["error err-503"], ["error err-503"]) == 0.0)
    check("entity-weighted WER penalizes entity", entity_weighted_wer(["error err-503"], ["error wrong"]) > 0)


def main() -> int:
    run_checks()
    for name, ok, got in _results:
        suffix = f"  | got: {got}" if not ok else ""
        print(f"{'PASS' if ok else 'FAIL'} - {name}{suffix}")
    failures = [r for r in _results if not r[1]]
    print(f"\n{len(_results) - len(failures)}/{len(_results)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
