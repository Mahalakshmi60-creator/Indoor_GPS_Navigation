"""Process a floor-plan photograph into a probabilistic occupancy map."""

import sys
from indoor_nav.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["process-floorplan", *sys.argv[1:]]))
