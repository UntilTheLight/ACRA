"""Run the archived CUDA notch replay with explicit input and output paths."""

import argparse
from pathlib import Path

import diagnose_notch as replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Authorized self-recorded input tree")
    parser.add_argument("--output", type=Path, required=True, help="New directory for replay outputs")
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[1]
    replay.ROOT = args.inputs.resolve(strict=True)
    replay.OUTPUT = args.output.resolve()
    replay.COMPLETION = package / "local_diagnostics"
    replay.WEIGHTED = package / "local_diagnostics"
    replay.EVALUATIONS = [
        replay.ROOT / f"cv100_external_cn_{suffix}"
        for suffix in ("leaveblock_20261204", "new_20261204", "new_20261205")
    ]
    replay.OUTPUT.mkdir(parents=True, exist_ok=False)
    replay.main()


if __name__ == "__main__":
    main()
