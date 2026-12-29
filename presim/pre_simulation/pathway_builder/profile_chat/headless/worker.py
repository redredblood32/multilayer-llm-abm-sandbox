"""CLI entry point for a detached completed-profile chat worker."""

from __future__ import annotations

import argparse
import sys
import traceback

from .runner import run_worker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    try:
        run_worker(args.run_dir)
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
