"""Pytest configuration for TDA tests."""

from pathlib import Path
import sys

ROOT_PATH = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT_PATH / "src"

for path in (str(ROOT_PATH), str(SRC_PATH)):
    if path not in sys.path:
        sys.path.insert(0, path)
