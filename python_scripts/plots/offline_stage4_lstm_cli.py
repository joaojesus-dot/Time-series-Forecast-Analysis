from __future__ import annotations

from pathlib import Path
import sys

if __package__ in {None, ""}:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plots.offline_stage4_lstm import main


if __name__ == "__main__":
    raise SystemExit(main())
