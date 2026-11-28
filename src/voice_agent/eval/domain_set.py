"""Build the scripted domain eval set: recording sheet -> manifest -> coverage report.

    python -m voice_agent.eval.domain_set --build-sheet
    # record data/domain/audio/<id>.wav for every row of recording_sheet.csv
    python -m voice_agent.eval.domain_set --assemble
    python -m voice_agent.eval.domain_set --report

Why a *scripted* set
    Random audio cannot substantiate a domain claim. Every utterance in
    ``configs/domain_eval_prompts.yaml`` is written to contain the exact things
    commercial STT fails on for Hinglish support calls: error codes, ticket ids,
    versions, plan names and Hindi/English code-switching. Because it is read
    speech, the prompt text is the ground truth -- no manual transcription.

The ``alt`` field
    Hinglish is legitimately written in Devanagari *or* Latin script. Scoring
    only one form measures which script a model picked, not its accuracy. Every
    Devanagari utterance therefore carries a romanised ``alt``; the benchmark
    picks the best-matching variant per utterance, for every system equally.

The manifest is written in the same JSONL shape ``data/sources.py`` already
consumes, so the same recordings can be used both for benchmarking *and* as
the ``local_domain`` fine-tuning source.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import PROJECT_ROOT
from ..data.normalize import classify_script, code_switch_stats, extract_entities
from ..utils.logging import get_logger

__all__ = ["Utterance", "DomainSet", "load_domain_set", "build_sheet", "assemble", "report"]

logger = get_logger("eval.domain_set")

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".webm")

RECORDING_GUIDE = """
RECORDING GUIDE
---------------
* One take per row. Read the `text` column exactly as written (Devanagari or English).
* Speak naturally -- a little hesitation and filler is realistic and welcome.
* 16 kHz mono WAV is ideal, but any format/rate works (we resample on load).
* Save as  data/domain/audio/<id>.<ext>   e.g. bil_001.wav
* Vary it: record some takes on a phone (8 kHz, narrowband) and some on a laptop,
  because telephony degradation is exactly where commercial STT drops domain terms.
* Aim for 60-200 takes. Below ~60 the WER confidence interval is too wide to
  separate systems; above ~200 the returns are small.
* Optionally have 2 speakers record the whole set (suffix ids, e.g. bil_001_s2).
"""


@dataclass
class Utterance:
    id: str
    category: str
    text: str
    alt: List[str] = field(default_factory=list)

    @property
    def variants(self) -> List[str]:
        return [self.text, *self.alt]


@dataclass
class DomainSet:
    meta: Dict[str, Any]
    categories: List[Dict[str, str]]
    utterances: List[Utterance]

    @property
    def audio_dir(self) -> Path:
        return _resolve(self.meta.get("audio_dir", "data/domain/audio"))

    @property
    def sheet_path(self) -> Path:
        return _resolve(self.meta.get("sheet_path", "data/domain/recording_sheet.csv"))

    @property
    def manifest_path(self) -> Path:
        return _resolve(self.meta.get("manifest_path", "data/domain/eval_manifest.jsonl"))


def _resolve(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_domain_set(path: str | Path) -> DomainSet:
    import yaml

    payload = yaml.safe_load(_resolve(path).read_text(encoding="utf-8"))
    utterances = [
        Utterance(
            id=str(item["id"]),
            category=str(item.get("category", "uncategorised")),
            text=str(item["text"]),
            alt=[str(a) for a in (item.get("alt") or [])],
        )
        for item in payload.get("utterances", [])
    ]
    if not utterances:
        raise ValueError(f"no utterances in {path}")
    ids = [u.id for u in utterances]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate utterance ids: {duplicates}")
    return DomainSet(
        meta=payload.get("meta", {}) or {},
        categories=payload.get("categories", []) or [],
        utterances=utterances,
    )


# --------------------------------------------------------------------------- #
# 1. recording sheet
# --------------------------------------------------------------------------- #
def build_sheet(ds: DomainSet, force: bool = False) -> Path:
    ds.audio_dir.mkdir(parents=True, exist_ok=True)
    sheet = ds.sheet_path
    if sheet.exists() and not force:
        logger.warning("%s already exists; pass --force to overwrite", sheet)
        return sheet
    sheet.parent.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["filename", "id", "category", "script", "text_to_read", "acceptable_alternates", "notes"]
        )
        for utt in ds.utterances:
            writer.writerow(
                [
                    f"{utt.id}.wav",
                    utt.id,
                    utt.category,
                    classify_script(utt.text),
                    utt.text,
                    " | ".join(utt.alt),
                    "",
                ]
            )
    logger.info("wrote %s (%d rows)", sheet, len(ds.utterances))
    print(RECORDING_GUIDE)
    print(f"audio dir : {ds.audio_dir}")
    print(f"sheet     : {sheet}")
    return sheet


# --------------------------------------------------------------------------- #
# 2. manifest (audio + reference)
# --------------------------------------------------------------------------- #
def _find_audio(ds: DomainSet, utt_id: str) -> Optional[Path]:
    for ext in AUDIO_EXTS:
        candidate = ds.audio_dir / f"{utt_id}{ext}"
        if candidate.exists():
            return candidate
    return None


def assemble(ds: DomainSet, require_all: bool = False) -> Path:
    rows: List[Dict[str, Any]] = []
    missing: List[str] = []
    for utt in ds.utterances:
        audio = _find_audio(ds, utt.id)
        if audio is None:
            missing.append(utt.id)
            continue
        try:
            rel = audio.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            rel = str(audio)
        rows.append(
            {
                "id": utt.id,
                "audio": rel,
                "text": utt.text,
                "alt": utt.alt,
                "category": utt.category,
                "lang": classify_script(utt.text),
                "source": "domain_eval",
            }
        )

    if missing and require_all:
        raise SystemExit(f"{len(missing)} recording(s) missing, e.g. {missing[:8]} (--allow-missing to proceed)")
    if missing:
        logger.warning("%d/%d recordings missing (skipped): %s", len(missing), len(ds.utterances), missing[:8])
    if not rows:
        raise SystemExit(f"no recordings found in {ds.audio_dir}; run --build-sheet and record first")

    ds.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with ds.manifest_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info("wrote %s (%d utterances)", ds.manifest_path, len(rows))
    return ds.manifest_path


# --------------------------------------------------------------------------- #
# 3. coverage report
# --------------------------------------------------------------------------- #
def report(ds: DomainSet) -> Dict[str, Any]:
    manifest_rows: List[Dict[str, Any]] = []
    if ds.manifest_path.exists():
        manifest_rows = [
            json.loads(line)
            for line in ds.manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    per_category: Dict[str, int] = {}
    per_type: Dict[str, int] = {}
    scripts = {"devanagari": 0, "latin": 0, "mixed": 0}
    cs_ratios: List[float] = []
    no_entity: List[str] = []
    variant_mismatch: List[str] = []

    for utt in ds.utterances:
        per_category[utt.category] = per_category.get(utt.category, 0) + 1
        scripts[classify_script(utt.text)] = scripts.get(classify_script(utt.text), 0) + 1
        cs_ratios.append(code_switch_stats(utt.text)["code_switch_ratio"])
        entities = extract_entities(utt.text)
        if not entities:
            no_entity.append(utt.id)
        for _, etype in entities:
            per_type[etype] = per_type.get(etype, 0) + 1
        # Every variant must expose the SAME entities. If one variant hides an
        # entity the benchmark's best-match rule would let a system erase the
        # entity and still look perfect on Entity Error Rate -- silently.
        if len(utt.variants) > 1:
            entity_sets = {
                frozenset(form for form, _ in extract_entities(v)) for v in utt.variants
            }
            if len(entity_sets) > 1:
                variant_mismatch.append(utt.id)

    total_duration_s = 0.0
    if manifest_rows:
        try:
            from ..utils.audio import duration_seconds, load_audio_file

            for row in manifest_rows:
                wav = load_audio_file(_resolve(row["audio"]))
                total_duration_s += duration_seconds(wav)
        except Exception as exc:  # audio stack absent locally is fine
            logger.debug("duration skipped: %s", exc)

    categories_seen = {c["id"] for c in ds.categories}
    unknown = sorted({u.category for u in ds.utterances} - categories_seen) if categories_seen else []

    summary = {
        "utterances_total": len(ds.utterances),
        "recorded": len(manifest_rows),
        "missing": len(ds.utterances) - len(manifest_rows),
        "audio_minutes": round(total_duration_s / 60.0, 2) if total_duration_s else None,
        "per_category": per_category,
        "script_distribution": scripts,
        "mean_code_switch_ratio": round(sum(cs_ratios) / len(cs_ratios), 4) if cs_ratios else 0.0,
        "entities_total": sum(per_type.values()),
        "entities_per_type": per_type,
        "utterances_without_entity": no_entity,
        "utterances_needing_alternate_transcript": [
            u.id for u in ds.utterances if "devanagari" in classify_script(u.text) and not u.alt
        ],
        # Non-empty here means a scoring bug waiting to happen: see the comment above.
        "variant_entity_mismatches": variant_mismatch,
        "unknown_category_ids": unknown,
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if variant_mismatch:
        print(
            f"\nWARNING: {len(variant_mismatch)} utterance(s) whose `alt` transcripts expose a "
            f"different entity set than `text`: {variant_mismatch[:8]}. The benchmark's "
            "best-match scoring would under-count entities for these; align the surface forms "
            "(e.g. write `err-503`, not `err 503`) so every variant yields the same entities."
        )
    if no_entity:
        if len(no_entity) > len(ds.utterances) * 0.4:
            print("\nWARNING: >40% of utterances contain no domain entity; the EER metric will be weak.")
    if unknown:
        print(f"\nWARNING: categories not declared in `categories`: {unknown}")
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build/validate the scripted domain eval set.")
    parser.add_argument("--prompts", default="configs/domain_eval_prompts.yaml")
    parser.add_argument("--build-sheet", action="store_true", help="write recording_sheet.csv")
    parser.add_argument("--assemble", action="store_true", help="write eval_manifest.jsonl from recordings")
    parser.add_argument("--report", action="store_true", help="print coverage statistics")
    parser.add_argument("--all", action="store_true", help="build-sheet + assemble + report")
    parser.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    parser.add_argument("--require-all", action="store_true", help="fail if any recording is missing")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    ds = load_domain_set(args.prompts)
    did_something = False

    if args.all or args.build_sheet:
        build_sheet(ds, force=args.force)
        did_something = True
    if args.all or args.assemble:
        try:
            assemble(ds, require_all=args.require_all)
        except SystemExit as exc:
            if args.all:
                print(f"assemble skipped: {exc}")
            else:
                raise
        did_something = True
    if args.all or args.report or not did_something:
        report(ds)


if __name__ == "__main__":
    main()
