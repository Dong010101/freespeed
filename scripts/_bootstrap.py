"""Use sibling source checkouts without pip-installing into shared environments."""

import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
for path in (
    PROJECT,
    Path(os.environ.get("FREESPEED_FORCEBENCH_ROOT", WORKSPACE / "ForceBenchWeb")),
    Path(os.environ.get("FREESPEED_OPENPI_ROOT", WORKSPACE / "openpi")) / "src",
    Path(os.environ.get("FREESPEED_OPENPI_ROOT", WORKSPACE / "openpi")) / "packages/openpi-client/src",
    Path(os.environ.get("FREESPEED_PTS_ROOT", WORKSPACE / "pts")) / "src",
):
    sys.path.insert(0, str(path))

