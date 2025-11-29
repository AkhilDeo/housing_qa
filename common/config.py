"""Shared configuration and constants for HousingQA."""

from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path.cwd()
DEFAULT_DATASET = PROJECT_ROOT / "data/questions.json"
DEFAULT_STATUTES = PROJECT_ROOT / "data/statutes_used.tsv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "generated_prolog"
DEFAULT_STATUTE_PROGRAM_DIR = PROJECT_ROOT / "generated_statutes" / "programs"

CODE_DIRNAME = "programs"
METADATA_DIRNAME = "metadata"
STATUTE_COPY_DIRNAME = "statutes"
CODE_FILENAME = "housingqa_{idx:05d}.pl"
STATUTE_FILENAME = "housingqa_statute_{idx:07d}.pl"
STATUTE_BUNDLE_TEMPLATE = "housingqa_bundle_{idx:05d}.pl"

DEFAULT_MODEL = "gpt-5-2025-08-07"
DEFAULT_TEMPERATURE = 0.3
DEFAULT_REASONING_EFFORT = "medium"
DEFAULT_MAX_OUTPUT_TOKENS = 12288
DEFAULT_MAX_WORKERS = max(1, (os.cpu_count() or 2) // 2)
DEFAULT_SWIPL_TIMEOUT = 30

SUMMARY_FILENAME = "prolog_generation_summary.json"
RESULTS_JSONL = "results.jsonl"
BATCH_REQUESTS_JSONL = "batch_requests.jsonl"

ANSWER_RE = re.compile(r"housing_answer\((\d+),\s*([a-zA-Z_]+)\)", re.IGNORECASE)
PROLOG_BLOCK_RE = re.compile(r"```prolog(.*?)```", re.IGNORECASE | re.DOTALL)
NON_TEMPERATURE_PREFIXES = ("gpt-5",)
