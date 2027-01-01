"""Train LSTM, TCN, or uncertainty-aware inertial displacement models."""

import sys
from indoor_nav.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
