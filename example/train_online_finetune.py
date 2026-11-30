# -*- coding: utf-8 -*-
"""Backward-compatible entry for Chapter-2 online adaptation.

Canonical implementation: ``online_adaptation.trainer``.
Existing commands using this file remain valid.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from online_adaptation.trainer import main

if __name__ == "__main__":
    main()
