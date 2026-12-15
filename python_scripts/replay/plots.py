"""Render completed replay artifacts with Matplotlib."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..plots.stage_5_replay import render_boiler, render_comparison, render_demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--comparison", action="store_true", help="Render a model comparison run.")
    mode.add_argument("--boiler", action="store_true", help="Render the historical boiler persistence replay.")
    args = parser.parse_args()
    if args.comparison:
        outputs = render_comparison(args.directory)
    else:
        render = render_boiler if args.boiler else render_demo
        outputs = [render(args.directory)]
    for output in outputs:
        print(output.resolve())


if __name__ == "__main__":
    main()
