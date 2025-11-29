#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def run_swipl(path: Path, swipl: str, timeout: int) -> int:
    proc = subprocess.run([
        swipl,
        '-q',
        '-t',
        'halt',
        '-s',
        str(path),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout, check=False)
    print('SWI-Prolog stdout:' + (proc.stdout or ''))
    print('SWI-Prolog stderr:' + (proc.stderr or ''))
    if proc.returncode == 0:
        print('Compile succeeded.')
    else:
        print(f'Compile failed with return code {proc.returncode}.')
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description='Compile a Prolog statute module.')
    parser.add_argument('path', type=Path, help='Path to the .pl file to compile')
    parser.add_argument('--swipl', default='swipl', help='Path to the SWI-Prolog executable')
    parser.add_argument('--timeout', type=int, default=20, help='Seconds before SWI-Prolog is killed')
    args = parser.parse_args()
    run_swipl(args.path, args.swipl, args.timeout)


if __name__ == '__main__':
    main()
