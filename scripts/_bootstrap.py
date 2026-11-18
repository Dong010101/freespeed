"""Use sibling source checkouts without pip-installing into shared environments."""

from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
for path in (
    PROJECT,
    WORKSPACE / "ForceBenchWeb",
    WORKSPACE / "openpi" / "src",
    WORKSPACE / "openpi" / "packages" / "openpi-client" / "src",
):
    sys.path.insert(0, str(path))

