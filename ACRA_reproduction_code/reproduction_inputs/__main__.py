"""Generate public-dataset references in a separate work directory."""

import argparse
from pathlib import Path

from . import materialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(materialize(args.output_dir))


if __name__ == "__main__":
    main()
