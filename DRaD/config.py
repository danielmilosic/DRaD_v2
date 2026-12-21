"""Central configuration. Nothing else in DRaD should hardcode paths or defaults.

Set the environment variable DRAD_ROOT to move all raw/reduced/plot/log
directories somewhere else (default: current working directory).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

ROOT = Path(os.environ.get("DRAD_ROOT", ".")).resolve()
NATIVE_DIR = Path(os.environ.get("DRAD_NATIVE_DIR", "/localdata/USER/dmilosic/reduced_insitu_data")).expanduser()
REDUCED_DIR = ROOT / "reduced_data"
PLOT_DIR = ROOT / "plots"
LOG_DIR = ROOT / "logs"

PIPELINE_VERSION = "2.0.0"
PIPELINE_MAJOR = PIPELINE_VERSION.split(".")[0]

# Products written for every month. None = native (finest) cadence of the
# spacecraft's reference instrument. Everything else is derived from native.
SAVE_CADENCES = (None, "6min")
PLOT_CADENCE = "6min"          # cadence used for the monthly overview plot
COORD_STEP = "10min"           # spacing of the ephemeris samples that are splined
FALLBACK_CADENCE = "1min"      # grid used when a month has no data at all

# Add the old column names (P_t, P) on load so existing plotting code keeps
# working. They are NOT stored on disk.
LEGACY_COLUMNS = True


def setup_logging(level: int = logging.INFO) -> None:
    logger = logging.getLogger("DRaD")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
