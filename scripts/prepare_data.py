"""python scripts/prepare_data.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judge.data import PREPARERS


def main():
    names = sys.argv[1:] or list(PREPARERS)
    for n in names:
        print(f"{n}: {PREPARERS[n]()} par")


if __name__ == "__main__":
    main()
