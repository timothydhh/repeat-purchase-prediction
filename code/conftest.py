"""Pytest configuration: makes `src` and `make_synthetic` importable from tests/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
