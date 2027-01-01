"""Generate a Markdown report for an existing experiment run ID."""

import sys
from indoor_nav.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["report", *sys.argv[1:]]))
