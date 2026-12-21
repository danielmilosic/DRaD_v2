"""SOLAR-1 (formerly SWFO-L1): MAG and SWiPS netCDF files from NCEI.

UNVERIFIED: the variable names below are guesses, not taken from a real file or the product guide.
If none match, the reader raises KeyError listing what the file contains; put the right names in the
*_VARS tuples. There is no automatic download: get the files from
https://archive.data.noaa.gov/satellite-spaceweather#SWFO/SOLAR-1/ and put them in
<root>/solar_1_data/mag and <root>/solar_1_data/swips.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from .. import cdfutil as cu
from ._common import clean, gse_to_rtn
from .base import Spacecraft, install_module_api

log = logging.getLogger(__name__)

TIME_VARS = ("time",)
B_GSE_VARS = ("b_gse", "B_GSE")
V_GSE_VARS = ("proton_velocity_gse", "velocity_gse", "V_GSE")
N_VARS = ("proton_density", "density")
T_VARS = ("proton_temperature", "temperature")          # assumed Kelvin


def _pick(ds, candidates):
    for c in candidates:
        if c in ds.variables:
            return ds[c].values
    raise KeyError(f"none of {candidates} in file; variables are {list(ds.variables)}")


class Solar1(Spacecraft):
    name = "solar_1"
    horizons_id = "31"                  # Sun-Earth L1 point, stands in for the spacecraft
    spacecraft_id = 10
    first_month = "2026-01"
    raw_root = "solar_1_data"

    instruments = {
        "mag": ["B_R", "B_T", "B_N", "B"],
        "plasma": ["V_R", "V_T", "V_N", "V", "N", "T"],
    }
    rms = {"mag": ["B"]}
    reference = ("plasma",)
    sw_limits = {"V": (0, 3000, "group")}

    def download(self, timeframe):
        log.warning("solar_1: no automatic download, place NCEI netCDF files below %s", self.root)

    def find_raw(self, t0, t1):
        def find(sub):
            out = []
            for f in sorted((self.root / sub).rglob("*.nc")):
                m = re.search(r"(?<!\d)(20\d{6})", f.name)      # first date in the name = data start
                if m and t0.replace("-", "") <= m.group(1) <= t1.replace("-", ""):
                    out.append(str(f))
            return out

        return {"mag": find("mag"), "plasma": find("swips")}

    def read_instrument(self, name, files):
        import xarray as xr

        with xr.open_dataset(files[0]) as ds:
            t = pd.DatetimeIndex(_pick(ds, TIME_VARS))
            if name == "mag":
                b = gse_to_rtn(t, clean(_pick(ds, B_GSE_VARS)))
                return cu.frame(t, B_R=b[:, 0], B_T=b[:, 1], B_N=b[:, 2], B=np.linalg.norm(b, axis=1))
            v = gse_to_rtn(t, clean(_pick(ds, V_GSE_VARS)))
            n, T = clean(_pick(ds, N_VARS)), clean(_pick(ds, T_VARS))
            return cu.frame(t, V_R=v[:, 0], V_T=v[:, 1], V_N=v[:, 2], V=np.linalg.norm(v, axis=1), N=n, T=T)


install_module_api(Solar1(), globals())
