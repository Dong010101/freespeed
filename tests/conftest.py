import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(os.environ.get(
    "FREESPEED_FORCEBENCH_ROOT", PROJECT.parent / "ForceBenchWeb"))))
sys.path.insert(0, str(Path(os.environ.get(
    "FREESPEED_PTS_ROOT", PROJECT.parent / "pts")) / "src"))
