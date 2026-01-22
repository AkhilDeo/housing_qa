"""File I/O utilities for HousingQA."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

from .config import PROJECT_ROOT

try:
    from dotenv import load_dotenv as _load_dotenv
except ImportError:
    _load_dotenv = None


def load_local_env() -> None:
    candidates = [PROJECT_ROOT / ".env", PROJECT_ROOT.parent / ".env"]
    for env_path in candidates:
        if not env_path.exists():
            continue
        if _load_dotenv is None:
            logging.warning("python-dotenv missing; skipping %s", env_path)
            return
        _load_dotenv(dotenv_path=env_path, override=False)
        break


def _coerce_path(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise argparse.ArgumentTypeError(f"{path} does not exist")
    return path


def ensure_dirs(*dirs: Path) -> None:
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)


def load_questions(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zfp:
            target = "questions.json"
            if target not in zfp.namelist():
                target = zfp.namelist()[0]
            with zfp.open(target) as payload:
                return json.load(payload)
    else:
        with path.open() as payload:
            return json.load(payload)


def _extract_statutes(sample: Any) -> List[Dict[str, Any]]:
    if isinstance(sample, dict):
        return sample.get("statutes", []) or []
    return getattr(sample, "statutes", []) or []


def collect_required_statute_ids(samples: Iterable[Any]) -> Set[int]:
    statute_ids: Set[int] = set()
    for sample in samples:
        for statute in _extract_statutes(sample):
            statute_idx = statute.get("statute_idx")
            if statute_idx is None:
                continue
            try:
                statute_ids.add(int(statute_idx))
            except (TypeError, ValueError):
                continue
    return statute_ids


def load_statutes_map(tsv_path: Path, statute_ids: Set[int]) -> Dict[int, Dict[str, str]]:
    if not statute_ids:
        return {}
    csv.field_size_limit(min(2147483647, csv.field_size_limit() * 100))
    statutes: Dict[int, Dict[str, str]] = {}
    with tsv_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            try:
                idx = int(row["idx"])
            except (TypeError, ValueError, KeyError):
                continue
            if idx not in statute_ids:
                continue
            statutes[idx] = {
                "citation": row.get("citation") or "",
                "text": (row.get("text") or "").strip(),
                "state": row.get("state") or "",
                "path": row.get("path") or "",
            }
            if len(statutes) == len(statute_ids):
                break
    missing = statute_ids - statutes.keys()
    if missing:
        logging.warning("Missing %d statutes in %s", len(missing), tsv_path)
    return statutes
