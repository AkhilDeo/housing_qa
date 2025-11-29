#!/usr/bin/env python3
"""Semantic equivalence experiments for HousingQA statute modules.

This script samples compiled statute modules, asks judge models whether the Prolog matches the
natural language statute, retries the judgement three times with majority voting, and finally
regenerates two additional Prolog modules so that a stronger judge can check self-consistency across
three candidates. Results are persisted as JSONL so individual statutes flagged by each method are
easy to inspect and compare.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import textwrap
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from openai import OpenAI

from prepare_statutes import (
    DEFAULT_GENERATOR_MODEL,
    DEFAULT_GENERATOR_REASONING,
    DEFAULT_GENERATOR_TEMPERATURE,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_STATUTES,
    PROJECT_ROOT,
    _response_to_jsonable,
    collect_text,
    extract_prolog_block,
    load_local_env,
    load_statutes_map,
    reasoning_kwargs,
    temperature_kwargs,
)

DEFAULT_METADATA_DIR = PROJECT_ROOT / "generated_statutes" / "metadata"
DEFAULT_PROGRAM_DIR = PROJECT_ROOT / "generated_statutes" / "programs"
DEFAULT_SAMPLE_SIZE = 100
DEFAULT_JUDGE_MODEL = "gpt-5-2025-08-07"
DEFAULT_JUDGE_TEMPERATURE = 0.15
DEFAULT_JUDGE_REASONING = "low"
DEFAULT_JUDGE_MAX_OUTPUT_TOKENS = 1024
DEFAULT_STRONG_JUDGE_MODEL = "gpt-5.5-preview"
DEFAULT_STRONG_JUDGE_TEMPERATURE = 0.05
DEFAULT_STRONG_JUDGE_REASONING = "medium"
DEFAULT_STRONG_JUDGE_MAX_OUTPUT_TOKENS = 1536
TRIPLE_JUDGE_VOTES = 3  # total votes; the single-judge pass counts as the first vote
SELF_CONSISTENCY_MODULES = 3  # total modules checked per statute (existing + 2 regenerations)


@dataclass
class CompiledStatute:
    idx: int
    citation: str
    program_path: Path
    metadata_path: Path


@dataclass
class JudgeResult:
    equivalent: Optional[bool]
    parsed: Optional[Dict[str, Any]]
    raw_text: str
    raw_response: Optional[Dict[str, Any]]
    error: Optional[str] = None


def parse_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "y", "1", "equivalent"}:
            return True
        if normalized in {"false", "no", "n", "0", "inequivalent"}:
            return False
    return None


def extract_json_object(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not text:
        return None, "empty_text"
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None, "no_json_object"
    snippet = cleaned[start : end + 1]
    try:
        return json.loads(snippet), None
    except json.JSONDecodeError as exc:
        return None, f"json_error: {exc}"


def load_compiled_statutes(metadata_dir: Path, program_dir: Path) -> List[CompiledStatute]:
    compiled: List[CompiledStatute] = []
    for metadata_path in sorted(metadata_dir.glob("housingqa_statute_*.json")):
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logging.warning("Skipping %s (unreadable): %s", metadata_path.name, exc)
            continue
        compile_ok = payload.get("compile", {}).get("ok")
        if not compile_ok:
            continue
        idx = payload.get("statute_idx")
        if idx is None:
            continue
        try:
            idx_int = int(idx)
        except (TypeError, ValueError):
            continue
        citation = payload.get("citation") or f"statute_idx={idx_int}"
        recorded_program = payload.get("program_path")
        candidates = []
        if recorded_program:
            candidates.append(Path(recorded_program).expanduser())
        candidates.append(program_dir / f"housingqa_statute_{idx_int:07d}.pl")
        candidates.append(program_dir / f"{metadata_path.stem}.pl")
        program_path: Optional[Path] = None
        seen: Set[str] = set()
        for candidate in candidates:
            candidate = candidate.resolve()
            if str(candidate) in seen:
                continue
            seen.add(str(candidate))
            if candidate.exists():
                program_path = candidate
                break
        if not program_path:
            logging.warning("Compiled metadata %s missing program; skipping statute %s.", metadata_path.name, idx_int)
            continue
        compiled.append(CompiledStatute(idx=idx_int, citation=citation, program_path=program_path, metadata_path=metadata_path))
    return compiled


def sample_compiled(statutes: Sequence[CompiledStatute], sample_size: int, seed: int) -> List[CompiledStatute]:
    if sample_size <= 0 or sample_size >= len(statutes):
        return list(statutes)
    rng = random.Random(seed)
    return rng.sample(list(statutes), sample_size)


def read_program(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def run_semantic_judge(
    client: OpenAI,
    *,
    statute_idx: int,
    citation: str,
    statute_text: str,
    prolog_text: str,
    model: str,
    temperature: float,
    reasoning_effort: str,
    max_output_tokens: int,
    label: str,
) -> JudgeResult:
    user_content = textwrap.dedent(
        f"""
        Statute idx: {statute_idx}
        Citation: {citation}

        Natural language statute:
        {statute_text.strip()}

        Candidate Prolog module:
        ```prolog
        {prolog_text.strip()}
        ```
        """
    ).strip()
    messages = [
        {
            "role": "system",
            "content": textwrap.dedent(
                """
                You are a meticulous US housing-law expert who verifies whether deterministic SWI-Prolog
                modules faithfully encode the supplied statute. Compare the duties, rights, remedies,
                and exceptions. Return a concise JSON object:
                {
                  "equivalent": true|false,
                  "justification": "...",
                  "missing_elements": ["..."],
                  "extra_elements": ["..."]
                }
                Only mark "equivalent": true when the code captures the major requirements without
                inventing contradictory logic.
                """
            ).strip(),
        },
        {"role": "user", "content": user_content},
    ]
    try:
        response = client.responses.create(
            model=model,
            input=messages,
            max_output_tokens=max_output_tokens,
            **temperature_kwargs(model, temperature),
            **reasoning_kwargs(reasoning_effort),
        )
    except Exception as exc:  # pragma: no cover - defensive
        logging.exception("Judge %s failed for statute %s", label, statute_idx)
        return JudgeResult(equivalent=None, parsed=None, raw_text="", raw_response=None, error=f"{type(exc).__name__}: {exc}")
    raw_payload = _response_to_jsonable(response)
    raw_text = collect_text(raw_payload or response)
    parsed, parse_error = extract_json_object(raw_text)
    equivalent = parse_bool((parsed or {}).get("equivalent")) if parsed else None
    error = parse_error if parse_error else None
    return JudgeResult(
        equivalent=equivalent,
        parsed=parsed,
        raw_text=raw_text,
        raw_response=raw_payload,
        error=error,
    )


def regenerate_module(
    client: OpenAI,
    *,
    statute_idx: int,
    citation: str,
    statute_text: str,
    model: str,
    temperature: float,
    reasoning_effort: str,
    max_output_tokens: int,
) -> Dict[str, Any]:
    user_content = textwrap.dedent(
        f"""
        Statute ID: {statute_idx}
        Citation: {citation}

        Statute text:
        {statute_text.strip()}
        """
    ).strip()
    system_prompt = textwrap.dedent(
        """
        You are an expert SWI-Prolog engineer. Convert the statute into a reusable module named
        housingqa_statute_<statute_idx>. Follow these rules:
        - Declare the module and export no predicates.
        - Encode each obligation/remedy explicitly.
        - Include brief comments citing source subsections.
        - Output only a single ```prolog fenced block containing the module.
        """
    ).strip()
    try:
        response = client.responses.create(
            model=model,
            input=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}],
            max_output_tokens=max_output_tokens,
            **temperature_kwargs(model, temperature),
            **reasoning_kwargs(reasoning_effort),
        )
    except Exception as exc:  # pragma: no cover - defensive
        logging.exception("Regeneration failed for statute %s", statute_idx)
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "raw_response": None,
            "raw_text": "",
            "module_text": "",
        }
    raw_payload = _response_to_jsonable(response)
    raw_text = collect_text(raw_payload or response)
    module_text = extract_prolog_block(raw_text)
    ok = bool(module_text.strip())
    return {
        "ok": ok,
        "module_text": module_text,
        "raw_text": raw_text,
        "raw_response": raw_payload,
    }


def run_self_consistency_judge(
    client: OpenAI,
    *,
    statute_idx: int,
    citation: str,
    statute_text: str,
    modules: List[Tuple[str, str]],
    model: str,
    temperature: float,
    reasoning_effort: str,
    max_output_tokens: int,
) -> JudgeResult:
    parts = [f"Statute idx: {statute_idx}", f"Citation: {citation}", "", "Natural language statute:", statute_text.strip(), ""]
    for label, module_text in modules:
        parts.extend(
            [
                f"{label}:",
                "```prolog",
                module_text.strip(),
                "```",
                "",
            ]
        )
    user_content = "\n".join(parts).strip()
    system_prompt = textwrap.dedent(
        """
        You are a strong judge that tests self-consistency across multiple independently translated
        SWI-Prolog modules for the same statute. Decide whether the modules encode materially
        equivalent logic. Return JSON with the following shape:
        {
          "all_equivalent": true|false,
          "pairwise": {"module_1_vs_module_2": true|false, ...},
          "flagged_modules": ["module_2", ...],
          "explanation": "Brief rationale"
        }
        """
    ).strip()
    try:
        response = client.responses.create(
            model=model,
            input=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}],
            max_output_tokens=max_output_tokens,
            **temperature_kwargs(model, temperature),
            **reasoning_kwargs(reasoning_effort),
        )
    except Exception as exc:  # pragma: no cover - defensive
        logging.exception("Self-consistency judge failed for statute %s", statute_idx)
        return JudgeResult(equivalent=None, parsed=None, raw_text="", raw_response=None, error=f"{type(exc).__name__}: {exc}")
    raw_payload = _response_to_jsonable(response)
    raw_text = collect_text(raw_payload or response)
    parsed, parse_error = extract_json_object(raw_text)
    equivalent = parse_bool((parsed or {}).get("all_equivalent")) if parsed else None
    return JudgeResult(
        equivalent=equivalent,
        parsed=parsed,
        raw_text=raw_text,
        raw_response=raw_payload,
        error=parse_error if parse_error else None,
    )


def ensure_paths(args: argparse.Namespace) -> None:
    if not args.run_id:
        args.run_id = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    base_log_dir = PROJECT_ROOT / "logs" / "statute_semantic_runs" / args.run_id
    if args.output_jsonl is None:
        args.output_jsonl = base_log_dir / "results.jsonl"
    if args.regen_dir is None:
        args.regen_dir = base_log_dir / "regenerated_modules"
    args.output_jsonl = Path(args.output_jsonl).expanduser().resolve()
    args.regen_dir = Path(args.regen_dir).expanduser().resolve()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.regen_dir.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run semantic equivalence experiments on compiled HousingQA statutes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--metadata-dir", type=lambda p: Path(p).expanduser(), default=DEFAULT_METADATA_DIR, help="Directory containing statute metadata JSON files.")
    parser.add_argument("--program-dir", type=lambda p: Path(p).expanduser(), default=DEFAULT_PROGRAM_DIR, help="Directory holding compiled statute Prolog modules.")
    parser.add_argument("--statutes-tsv", type=lambda p: Path(p).expanduser(), default=DEFAULT_STATUTES, help="TSV with natural language statute text.")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE, help="Number of compiled statutes to sample (<=0 means all).")
    parser.add_argument("--seed", type=int, default=13, help="Random seed for sampling.")
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL, help="Model for the single-shot and triple-vote judges.")
    parser.add_argument("--judge-temperature", type=float, default=DEFAULT_JUDGE_TEMPERATURE, help="Sampling temperature for the primary judge.")
    parser.add_argument("--judge-reasoning-effort", type=str, choices=("none", "low", "medium", "high"), default=DEFAULT_JUDGE_REASONING, help="Reasoning effort for the primary judge.")
    parser.add_argument("--judge-max-output-tokens", type=int, default=DEFAULT_JUDGE_MAX_OUTPUT_TOKENS, help="Max output tokens for the primary judge.")
    parser.add_argument("--strong-judge-model", type=str, default=DEFAULT_STRONG_JUDGE_MODEL, help="Model for the self-consistency judge.")
    parser.add_argument("--strong-judge-temperature", type=float, default=DEFAULT_STRONG_JUDGE_TEMPERATURE, help="Sampling temperature for the self-consistency judge.")
    parser.add_argument("--strong-judge-reasoning-effort", type=str, choices=("none", "low", "medium", "high"), default=DEFAULT_STRONG_JUDGE_REASONING, help="Reasoning effort for the self-consistency judge.")
    parser.add_argument("--strong-judge-max-output-tokens", type=int, default=DEFAULT_STRONG_JUDGE_MAX_OUTPUT_TOKENS, help="Max output tokens for the self-consistency judge.")
    parser.add_argument("--generator-model", type=str, default=DEFAULT_GENERATOR_MODEL, help="Model used to regenerate Prolog modules for self-consistency.")
    parser.add_argument("--generator-temperature", type=float, default=DEFAULT_GENERATOR_TEMPERATURE, help="Temperature for regenerated modules.")
    parser.add_argument("--generator-reasoning-effort", type=str, choices=("none", "low", "medium", "high"), default=DEFAULT_GENERATOR_REASONING, help="Reasoning effort for regenerated modules.")
    parser.add_argument("--generator-max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS, help="Max output tokens for regenerated Prolog modules.")
    parser.add_argument("--regen-dir", type=lambda p: Path(p).expanduser(), default=None, help="Directory to store regenerated modules for inspection.")
    parser.add_argument("--output-jsonl", type=lambda p: Path(p).expanduser(), default=None, help="Destination JSONL file for experiment results.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run identifier (used for log directories).")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level (DEBUG, INFO, etc.).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(asctime)s - %(levelname)s - %(message)s")
    ensure_paths(args)
    load_local_env()
    metadata_dir = args.metadata_dir
    program_dir = args.program_dir
    client = OpenAI()

    compiled = load_compiled_statutes(metadata_dir, program_dir)
    if not compiled:
        logging.error("No compiled statutes available under %s.", metadata_dir)
        raise SystemExit(1)
    sampled = sample_compiled(compiled, args.sample_size, args.seed)
    statute_ids: Set[int] = {item.idx for item in sampled}
    statutes_map = load_statutes_map(args.statutes_tsv, statute_ids)
    logging.info("Loaded %d compiled statutes; running experiments on %d sampled entries.", len(compiled), len(sampled))

    summary = {
        "single_equivalent": 0,
        "triple_majority_equivalent": 0,
        "self_consistency_equivalent": 0,
        "total": len(sampled),
        "single_flags": [],
        "triple_flags": [],
        "self_consistency_flags": [],
    }

    with args.output_jsonl.open("w", encoding="utf-8") as sink:
        for idx, entry in enumerate(sampled, start=1):
            statute_info = statutes_map.get(entry.idx, {})
            statute_text = (statute_info.get("text") or "").strip()
            if not statute_text:
                logging.warning("Statute text missing for idx=%s; skipping.", entry.idx)
                continue
            logging.info("Processing statute %s (%d/%d).", entry.idx, idx, len(sampled))
            base_module = read_program(entry.program_path)

            single_judge = run_semantic_judge(
                client,
                statute_idx=entry.idx,
                citation=entry.citation,
                statute_text=statute_text,
                prolog_text=base_module,
                model=args.judge_model,
                temperature=args.judge_temperature,
                reasoning_effort=args.judge_reasoning_effort,
                max_output_tokens=args.judge_max_output_tokens,
                label="single",
            )

            triple_votes: List[Tuple[str, JudgeResult]] = [("vote_1", single_judge)]
            while len(triple_votes) < TRIPLE_JUDGE_VOTES:
                label = f"vote_{len(triple_votes) + 1}"
                triple_votes.append(
                    (
                        label,
                        run_semantic_judge(
                            client,
                            statute_idx=entry.idx,
                            citation=entry.citation,
                            statute_text=statute_text,
                            prolog_text=base_module,
                            model=args.judge_model,
                            temperature=args.judge_temperature,
                            reasoning_effort=args.judge_reasoning_effort,
                            max_output_tokens=args.judge_max_output_tokens,
                            label=label,
                        ),
                    )
                )
            majority_equivalent = None
            valid_votes = [vote.equivalent for _, vote in triple_votes if vote.equivalent is not None]
            if valid_votes:
                yes_votes = sum(1 for vote in valid_votes if vote)
                no_votes = sum(1 for vote in valid_votes if vote is False)
                if yes_votes > no_votes:
                    majority_equivalent = True
                elif no_votes > yes_votes:
                    majority_equivalent = False

            regen_modules: List[Tuple[str, str]] = [("module_1_existing", base_module)]
            regen_records: List[Dict[str, Any]] = [
                {
                    "label": "module_1_existing",
                    "source": "compiled_program",
                    "path": str(entry.program_path),
                    "response": None,
                }
            ]
            for module_idx in range(2, SELF_CONSISTENCY_MODULES + 1):
                regen_result = regenerate_module(
                    client,
                    statute_idx=entry.idx,
                    citation=entry.citation,
                    statute_text=statute_text,
                    model=args.generator_model,
                    temperature=args.generator_temperature,
                    reasoning_effort=args.generator_reasoning_effort,
                    max_output_tokens=args.generator_max_output_tokens,
                )
                regen_label = f"module_{module_idx}"
                module_text = regen_result.get("module_text", "")
                regen_modules.append((regen_label, module_text))
                regen_file = args.regen_dir / f"statute_{entry.idx:07d}_{regen_label}.pl"
                if module_text:
                    regen_file.write_text(module_text + "\n", encoding="utf-8")
                regen_records.append(
                    {
                        "label": regen_label,
                        "source": "regenerated",
                        "path": str(regen_file),
                        "response": {
                            "ok": regen_result.get("ok"),
                            "error": regen_result.get("error"),
                            "raw_text": regen_result.get("raw_text"),
                            "raw_response": regen_result.get("raw_response"),
                        },
                    }
                )

            self_consistency = run_self_consistency_judge(
                client,
                statute_idx=entry.idx,
                citation=entry.citation,
                statute_text=statute_text,
                modules=regen_modules,
                model=args.strong_judge_model,
                temperature=args.strong_judge_temperature,
                reasoning_effort=args.strong_judge_reasoning_effort,
                max_output_tokens=args.strong_judge_max_output_tokens,
            )

            record = {
                "statute": {
                    "idx": entry.idx,
                    "citation": entry.citation,
                    "state": statute_info.get("state") or "",
                    "source_path": statute_info.get("path") or "",
                    "program_path": str(entry.program_path),
                },
                "single_judge": {
                    "equivalent": single_judge.equivalent,
                    "parsed": single_judge.parsed,
                    "raw_text": single_judge.raw_text,
                    "raw_response": single_judge.raw_response,
                    "error": single_judge.error,
                },
                "triple_judge": {
                    "majority_equivalent": majority_equivalent,
                    "votes": [
                        {
                            "label": label,
                            "equivalent": vote.equivalent,
                            "parsed": vote.parsed,
                            "raw_text": vote.raw_text,
                            "raw_response": vote.raw_response,
                            "error": vote.error,
                        }
                        for label, vote in triple_votes
                    ],
                },
                "self_consistency": {
                    "equivalent": self_consistency.equivalent,
                    "parsed": self_consistency.parsed,
                    "raw_text": self_consistency.raw_text,
                    "raw_response": self_consistency.raw_response,
                    "error": self_consistency.error,
                    "modules": regen_records,
                },
            }
            sink.write(json.dumps(record) + "\n")

            if single_judge.equivalent:
                summary["single_equivalent"] += 1
            else:
                summary["single_flags"].append(entry.idx)
            if majority_equivalent is True:
                summary["triple_majority_equivalent"] += 1
            elif majority_equivalent is False:
                summary["triple_flags"].append(entry.idx)
            if self_consistency.equivalent:
                summary["self_consistency_equivalent"] += 1
            else:
                summary["self_consistency_flags"].append(entry.idx)

    summary_path = args.output_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Wrote %s and %s.", args.output_jsonl, summary_path)


if __name__ == "__main__":
    main()
