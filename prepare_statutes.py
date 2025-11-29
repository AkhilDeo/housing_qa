#!/usr/bin/env python3
"""
Instead of regenerating statute logic per question, this script deduplicates every referenced
`statute_idx`, converts each one exactly once via the Responses API, compile-checks it with
SWI-Prolog, and stores both the module (`generated_statutes/programs/`) and a metadata record
(`generated_statutes/metadata/`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import shutil
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from openai import OpenAI

from common.api_client import (
    _response_to_jsonable,
    _responses_create_with_retries,
    collect_text,
    reasoning_kwargs,
    temperature_kwargs,
)
from common.config import (
    DEFAULT_DATASET,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_WORKERS,
    DEFAULT_MODEL,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_SWIPL_TIMEOUT,
    DEFAULT_TEMPERATURE,
    METADATA_DIRNAME,
    STATUTE_FILENAME,
    SUMMARY_FILENAME,
)
from common.file_ops import (
    _coerce_path,
    collect_required_statute_ids,
    ensure_dirs,
    load_local_env,
    load_questions,
    load_statutes_map,
)
from common.prolog_utils import (
    extract_prolog_block,
    existing_statute_is_valid,
    run_swipl_compile,
)

DEFAULT_OUTPUT_DIR = Path.cwd() / "generated_statutes"
DEFAULT_STATUTES = Path.cwd() / "data/statutes_used.tsv"
PROGRAMS_DIRNAME = "programs"
DEFAULT_GENERATOR_MODEL = DEFAULT_MODEL
DEFAULT_GENERATOR_TEMPERATURE = DEFAULT_TEMPERATURE
DEFAULT_GENERATOR_REASONING = DEFAULT_REASONING_EFFORT


@dataclass
class QuestionSample:
    idx: int
    statutes: List[Dict[str, Any]]

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "QuestionSample":
        return cls(idx=int(raw["idx"]), statutes=raw.get("statutes", []))


@dataclass
class StatuteSample:
    idx: int
    citation: str
    text: str
    state: str
    path: str


def _load_questions_as_samples(source_path: Path) -> List[QuestionSample]:
    data = load_questions(source_path)
    return [QuestionSample.from_dict(item) for item in data]


def build_statute_samples(
    samples: Sequence[QuestionSample],
    statutes_map: Dict[int, Dict[str, str]],
) -> List[StatuteSample]:
    unique: Dict[int, StatuteSample] = {}
    for sample in samples:
        for statute in sample.statutes:
            statute_idx = statute.get("statute_idx")
            try:
                idx = int(statute_idx)
            except (TypeError, ValueError):
                continue
            if idx in unique:
                continue
            source = statutes_map.get(idx, {})
            citation = source.get("citation") or statute.get("citation") or f"statute_idx={idx}"
            text = source.get("text") or statute.get("text") or statute.get("excerpt") or ""
            state = source.get("state") or statute.get("state") or ""
            path = source.get("path") or statute.get("path") or ""
            unique[idx] = StatuteSample(idx=idx, citation=citation, text=text.strip(), state=state, path=path)
    return sorted(unique.values(), key=lambda item: item.idx)


def format_statute_prompt(statute: StatuteSample) -> str:
    return textwrap.dedent(
        f"""
        Statute ID: {statute.idx}
        Citation: {statute.citation}
        State: {statute.state}
        Path: {statute.path}

        Statute text:
        {statute.text}
        """
    ).strip()




def metadata_points_to_valid_program(
    metadata_path: Path,
    fallback_program_path: Path,
    swipl_path: str,
    timeout: int,
) -> bool:
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive
        logging.debug("Unable to read metadata %s: %s", metadata_path, exc)
        return False
    program_candidates: List[Path] = []
    recorded = payload.get("program_path")
    if recorded:
        program_candidates.append(Path(recorded).expanduser())
    program_candidates.append(fallback_program_path)
    seen: Set[str] = set()
    for candidate in program_candidates:
        if not candidate:
            continue
        candidate_str = str(candidate)
        if candidate_str in seen:
            continue
        seen.add(candidate_str)
        if not candidate.exists():
            continue
        if existing_statute_is_valid(candidate, swipl_path, timeout):
            return True
    return False


def realtime_worker(
    statute: StatuteSample,
    statute_text: str,
    program_path: Path,
    metadata_path: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "statute_idx": statute.idx,
        "citation": statute.citation,
        "program_path": str(program_path),
        "metadata_path": str(metadata_path),
        "generation": {
            "model": args.generator_model,
            "temperature": args.generator_temperature,
            "reasoning_effort": args.generator_reasoning_effort,
            "max_output_tokens": args.max_output_tokens,
        },
        "compile": {
            "ok": False,
            "stdout": "",
            "stderr": "",
            "swipl_path": args.swipl_path,
            "timeout": args.swipl_timeout,
        },
        "status": "pending",
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        client = OpenAI()
        messages = [
            {
                "role": "system",
                "content": textwrap.dedent(
                    """
                    You are an expert US housing lawyer and SWI-Prolog engineer. Convert the supplied
                    statute into a deterministic Prolog knowledge base module that can be reused across
                    many questions.

                    Drafting rules:
                    - Declare `:- module(housingqa_statute_<statute_idx>, []).`
                    - Encode each duty/remedy as clear predicates; avoid question-specific facts.
                    - Include comments citing the statute sections for traceability.
                    - The module must be self-contained Prolog (no external includes besides built-ins).
                    - Output a single ```prolog fenced code block containing only the module code.
                    """
                ).strip(),
            },
            {"role": "user", "content": statute_text},
        ]
        response = _responses_create_with_retries(
            client,
            model=args.generator_model,
            input=messages,
            max_output_tokens=args.max_output_tokens,
            **temperature_kwargs(args.generator_model, args.generator_temperature),
            **reasoning_kwargs(args.generator_reasoning_effort),
        )
        raw_payload = _response_to_jsonable(response)
        record["generation"]["raw_response"] = raw_payload
        record["generation"]["raw_text"] = collect_text(raw_payload or response)
        module_text = extract_prolog_block(record["generation"].get("raw_text") or "")
        record["parsed_module_length"] = len(module_text)
        if not module_text.strip():
            record["status"] = "empty_module"
            return record
        program_path.parent.mkdir(parents=True, exist_ok=True)
        program_path.write_text(module_text + "\n", encoding="utf-8")
        compile_ok, stdout, stderr = run_swipl_compile(args.swipl_path, program_path, args.swipl_timeout)
        record["compile"].update({"ok": compile_ok, "stdout": stdout, "stderr": stderr})
        record["status"] = "ok" if compile_ok else "compile_error"
        return record
    except Exception as exc:  # pragma: no cover - defensive
        logging.exception("Statute worker failed for statute_idx=%s", statute.idx)
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
    finally:
        metadata_path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def summarize(records: List[Dict[str, Any]], skipped: int, output_dir: Path) -> None:
    counts: Dict[str, int] = {}
    compile_success = 0
    for record in records:
        status = record.get("status", "unknown")
        counts[status] = counts.get(status, 0) + 1
        if record.get("compile", {}).get("ok"):
            compile_success += 1
    payload = {
        "total_requested": len(records) + skipped,
        "processed": len(records),
        "skipped_existing": skipped,
        "compile_success": compile_success,
        "compile_failures": len(records) - compile_success,
        "status_counts": counts,
        "program_dir": str(output_dir / PROGRAMS_DIRNAME),
        "metadata_dir": str(output_dir / METADATA_DIRNAME),
    }
    (output_dir / SUMMARY_FILENAME).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def select_statutes(statutes: Sequence[StatuteSample], limit: int) -> List[StatuteSample]:
    if limit <= 0:
        return list(statutes)
    return list(statutes)[:limit]


def resolve_swipl_path(configured: str) -> str:
    candidates: List[str] = []
    seen: Set[str] = set()

    def push(value: Optional[str]) -> None:
        if not value:
            return
        text = str(value).strip()
        if not text or text in seen:
            return
        seen.add(text)
        candidates.append(text)

    push(configured)
    push(os.environ.get("SWIPL_PATH"))
    push(os.environ.get("SWI_PROLOG_PATH"))
    push("swipl")
    push(shutil.which("swipl"))
    for env_var in ("CONDA_PREFIX", "MAMBA_ROOT_PREFIX", "PREFIX"):
        base = os.environ.get(env_var)
        if base:
            push(str(Path(base) / "bin" / "swipl"))
    push(str(Path(sys.prefix) / "bin" / "swipl"))
    push(str(Path.home() / "bin" / "swipl"))

    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return configured


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate unique HousingQA statutes into reusable Prolog modules.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--questions-zip", type=_coerce_path, default=DEFAULT_DATASET, help="Path to HousingQA questions.json or .zip.")
    parser.add_argument("--statutes-tsv", type=_coerce_path, default=DEFAULT_STATUTES, help="Path to the trimmed statutes TSV used for hydration.")
    parser.add_argument("--output-dir", type=lambda p: Path(p).expanduser(), default=DEFAULT_OUTPUT_DIR, help="Directory for generated statutes + metadata.")
    parser.add_argument("--limit", type=int, default=5, help="Process only the first N statute IDs (<=0 means all).")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS, help="Number of concurrent API workers.")
    parser.add_argument("--generator-model", type=str, default=DEFAULT_GENERATOR_MODEL, help="Model used for statute translation.")
    parser.add_argument("--generator-temperature", type=float, default=DEFAULT_GENERATOR_TEMPERATURE, help="Sampling temperature for the generator.")
    parser.add_argument("--generator-reasoning-effort", type=str, choices=("none", "low", "medium", "high"), default=DEFAULT_GENERATOR_REASONING, help="Reasoning effort hint for the generator model.")
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS, help="Maximum output tokens per statute response.")
    parser.add_argument("--swipl-path", type=str, default="swipl", help="Path to the SWI-Prolog executable used for compile checks.")
    parser.add_argument("--swipl-timeout", type=int, default=DEFAULT_SWIPL_TIMEOUT, help="Seconds to allow SWI-Prolog to load a statute module.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip statutes whose module already exists and still compiles.")
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG logging.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    load_local_env()
    args.swipl_path = resolve_swipl_path(args.swipl_path)

    program_dir = (args.output_dir / PROGRAMS_DIRNAME).resolve()
    metadata_dir = (args.output_dir / METADATA_DIRNAME).resolve()
    ensure_dirs(program_dir, metadata_dir)

    questions = _load_questions_as_samples(args.questions_zip)
    statute_ids = collect_required_statute_ids(questions)
    statutes_map = load_statutes_map(args.statutes_tsv, statute_ids)
    statute_samples = build_statute_samples(questions, statutes_map)
    selected = select_statutes(statute_samples, args.limit)

    logging.info("Loaded %d HousingQA entries with %d unique statutes; processing %d statutes.", len(questions), len(statute_samples), len(selected))

    work_items: List[Tuple[StatuteSample, str, Path, Path]] = []
    skipped = 0
    for statute in selected:
        program_path = program_dir / STATUTE_FILENAME.format(idx=statute.idx)
        metadata_path = metadata_dir / f"{program_path.stem}.json"
        if program_path.exists():
            if existing_statute_is_valid(program_path, args.swipl_path, args.swipl_timeout):
                skipped += 1
                logging.info("Skipping statute %s (existing module compiles).", statute.idx)
                continue
            logging.info("Existing statute %s failed compile; regenerating.", statute.idx)
        elif args.skip_existing and metadata_path.exists():
            if metadata_points_to_valid_program(metadata_path, program_path, args.swipl_path, args.swipl_timeout):
                skipped += 1
                logging.info("Skipping statute %s (metadata references compiling module).", statute.idx)
                continue
            logging.info("Metadata for statute %s exists but module is missing/broken; regenerating.", statute.idx)
        statute_text = format_statute_prompt(statute)
        work_items.append((statute, statute_text, program_path, metadata_path))

    if not work_items:
        logging.info("No statute jobs to run (skipped=%d).", skipped)
        summarize([], skipped, args.output_dir)
        return

    max_workers = max(1, args.max_workers)
    logging.info("Running statute generation with %d workers.", max_workers)

    records: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(realtime_worker, statute, statute_text, program_path, metadata_path, args)
            for statute, statute_text, program_path, metadata_path in work_items
        ]
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            records.append(record)
            logging.info("Statute %s status: %s", record.get("statute_idx"), record.get("status"))

    summarize(records, skipped, args.output_dir)


if __name__ == "__main__":
    main()
