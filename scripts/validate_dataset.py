"""Validate datasets under data/raw/."""

import sys
from indoor_nav.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["validate-data", *sys.argv[1:]]))
