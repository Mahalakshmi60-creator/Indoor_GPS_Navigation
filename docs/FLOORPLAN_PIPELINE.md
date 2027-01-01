# Floor-Plan Processing Pipeline

1. **Image Load & Perspective Correction** (`mapping/perspective.py`): Attempts outer quadrilateral detection via OpenCV contours/Canny; supports manual four-corner override via `--corners`. Includes a DLT NumPy fallback for headless environments.
2. **Classical Segmentation** (`mapping/segmentation.py`): CLAHE contrast enhancement + adaptive thresholding + absolute dark wall mask + connected-component despeckling. Generates three normalized probability maps summing to 1: `p_free`, `p_occ`, and `p_unknown` (including a border halo around walls and ambiguous mid-tone zones).
3. **Doorway & Topological Extraction** (`mapping/vectorize.py`): Scans horizontal/vertical wall gaps within `[door_min_gap_m, door_max_gap_m]` and builds a coarse traversable clearance graph.
4. **Scale & Alignment** (`mapping/alignment.py`): Manual two-point known-distance calibration (`--scale-pixels`, `--scale-distance-m`). Uncalibrated schematic images trigger a clear warning and set `scale_calibrated: false`.
5. **Human-in-the-Loop Review**: Inspect `<name>_preview.png` and `<name>_meta.json` before enabling map constraints. Confirmed doors can be marked traversable with `ProbabilisticMap.apply_door_opening()`.
6. **Export** (`mapping/export.py`): Saves compressed `<name>.npz`, `<name>_meta.json`, and `<name>_preview.png`.
