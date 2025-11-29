"""Prolog utilities for HousingQA."""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

from .config import ANSWER_RE, PROLOG_BLOCK_RE


def extract_prolog_block(text: str) -> str:
    match = PROLOG_BLOCK_RE.search(text)
    if not match:
        return text.strip()
    return match.group(1).strip()


def extract_predicate_signatures(prolog_code: str) -> List[str]:
    signatures = []
    pattern = re.compile(r'^([a-z_][a-zA-Z0-9_]*(?:\([^)]*\))?)\s*(?::-.|\.)')

    for line in prolog_code.split('\n'):
        line = line.strip()
        if line.startswith('%') or line.startswith('/*') or not line:
            continue
        match = pattern.match(line)
        if match:
            sig = match.group(1)
            sig_normalized = re.sub(r'\b[A-Z][a-zA-Z0-9_]*\b', '_', sig)
            signatures.append(sig_normalized)

    return sorted(set(signatures))


def run_swipl(swipl_path: str, code_path: Path, timeout: int, cwd: Path) -> Tuple[int, str, str]:
    proc = subprocess.run(
        [swipl_path, "-q", "-t", "halt", "-s", str(code_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
        text=True,
        cwd=str(cwd),
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def run_swipl_compile(swipl_path: str, program_path: Path, timeout: int) -> Tuple[bool, str, str]:
    cmd = [swipl_path, "-q", "-t", "halt", "-s", str(program_path)]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
            text=True,
        )
    except FileNotFoundError:
        msg = f"SWI-Prolog not found at '{swipl_path}'. Install SWI-Prolog or pass --swipl-path."
        logging.error(msg)
        return False, "", msg
    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()
    ok = proc.returncode == 0 and "error:" not in stderr.lower()
    return ok, stdout, stderr


def parse_answer(stdout: str) -> Optional[Tuple[int, str]]:
    match = ANSWER_RE.search(stdout)
    if not match:
        return None
    return int(match.group(1)), match.group(2).lower()


def has_swipl_error(return_code: int, stderr: str) -> bool:
    if return_code != 0:
        return True
    if not stderr:
        return False
    return "ERROR:" in stderr


def existing_statute_is_valid(program_path: Path, swipl_path: str, timeout: int) -> bool:
    if not program_path.exists():
        return False
    compile_ok, _, _ = run_swipl_compile(swipl_path, program_path, timeout)
    return compile_ok
