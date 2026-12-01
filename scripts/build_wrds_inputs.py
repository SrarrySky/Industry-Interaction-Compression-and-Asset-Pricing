"""Build canonical S-route inputs from licensed WRDS CRSP/Compustat extracts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.wrds import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
