"""Command line: ``python -m quantsims list`` or ``python -m quantsims render <name|all>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from quantsims.registry import SIMULATIONS
from quantsims.render import save
from quantsims.style import apply_style


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quantsims", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the simulations")
    render = sub.add_parser("render", help="render simulations to mp4")
    render.add_argument("name", help="a simulation name, or 'all'")
    render.add_argument("--out", type=Path, default=Path("media"), help="output folder")
    render.add_argument("--fast", action="store_true", help="tiny sizes, for smoke tests")
    return parser


def _list() -> int:
    width = max(map(len, SIMULATIONS))
    for sim in SIMULATIONS.values():
        print(f"{sim.name:<{width}}  {sim.description}")
    return 0


def _render(name: str, out: Path, fast: bool) -> int:
    if name != "all" and name not in SIMULATIONS:
        valid = ", ".join(["all", *SIMULATIONS])
        print(f"unknown simulation {name!r}. Choose one of: {valid}", file=sys.stderr)
        return 2
    names = list(SIMULATIONS) if name == "all" else [name]
    apply_style()
    for n in names:
        path = save(SIMULATIONS[n].build(fast), out / f"{n}.mp4")
        print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "list":
        return _list()
    try:
        return _render(args.name, args.out, args.fast)
    except (RuntimeError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
