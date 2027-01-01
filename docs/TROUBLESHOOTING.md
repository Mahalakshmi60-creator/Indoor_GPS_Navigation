# Troubleshooting

- **`PyTorch is required for neural model training`**: Install PyTorch matching your Python version and CPU/CUDA setup (`pip install torch`). Note: check PyTorch wheel availability if using a bleeding-edge Python version such as 3.14; Python 3.11–3.13 has the widest prebuilt wheel support.
- **`OpenCV not installed`**: `perspective.py` and `segmentation.py` include NumPy/SciPy fallbacks for software tests, but for full floor-plan photo decoding and Canny/CLAHE processing install `pip install opencv-python-headless`.
- **No data found under `data/raw/`**: Place dataset files per `python -m indoor_nav.cli dataset-info`, or run `python -m indoor_nav.cli generate-synthetic` for a software smoke test.
- **Barometer unavailable on phone**: Expected on many Android devices; the logger and preprocessor record `baro_available = False` and disable floor-change tracking gracefully.
- **Magnetometer drift indoors**: Steel frames and elevators distort magnetic fields. Quality gating (`min_norm_ut`, `max_norm_ut`, `min_accuracy`) automatically rejects disturbed samples.
