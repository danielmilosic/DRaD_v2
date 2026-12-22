"""OMNI 1-min (propagated to the Earth bow shock). B and V are converted GSE -> RTN."""
from __future__ import annotations

import numpy as np

from .. import cdfutil as cu
from .base import Spacecraft, fmt, install_module_api, parse_timeframe

# CDAWeb OMNI_HRO_1MIN fill values (positive!). Verify against the FILLVAL attribute if in doubt.
FILL = {"flow_speed": 99999.0, "Vy": 99999.0, "proton_density": 999.0, "T": 9.9e7, "B": 9999.0}


class OMNI(Spacecraft):
    name = "omni"
    horizons_id = "3"             # as before (Earth-Moon barycentre); ~1 AU is all that matters here
    spacecraft_id = 6
    first_month = "1981-01"
    raw_root = "omni_data"

    instruments = {"omni": ["B_R", "B_T", "B_N", "B", "V", "V_T", "N", "T"]}
    rms = {"omni": ["B"]}
    reference = ("omni",)

    sw_limits = {"V": (0, 1000), "T": (0, 1e6), "B_N": (-100, 100), "S_P": (0, 50)}

    def download(self, timeframe):
        import pyspedas

        start, end = parse_timeframe(timeframe)
        pyspedas.omni.data(trange=[fmt(start), fmt(end)], time_clip=True, datatype="1min",
                           get_support_data=True, downloadonly=True)

    def find_raw(self, t0, t1):
        return {"omni": self._ff(self.root, t0, t1)}

    def read_instrument(self, name, files):
        df = cu.read_cdf(files, ["Epoch", "proton_density", "Vy", "flow_speed",
                                 "BX_GSE", "BY_GSE", "BZ_GSE", "T"])
        t = cu.to_datetime_index(df["Epoch"], "cdf_epoch")
        bx, by, bz = (cu.mask_ge(df[c].to_numpy(float), FILL["B"]) for c in ("BX_GSE", "BY_GSE", "BZ_GSE"))
        v = cu.mask_ge(df["flow_speed"].to_numpy(float), FILL["flow_speed"])
        vy = cu.mask_ge(df["Vy"].to_numpy(float), FILL["Vy"])
        n = cu.mask_ge(df["proton_density"].to_numpy(float), FILL["proton_density"])
        T = cu.mask_ge(df["T"].to_numpy(float), FILL["T"])
        v = np.where(v > 0, v, np.nan)
        n = np.where(n > 0, n, np.nan)
        T = np.where(T > 0, T, np.nan)
        T = np.where(T < 9000000, T, np.nan)
        # GSE -> RTN (up to the few-degree ecliptic/solar-equator tilt): R = -X, T = -Y, N = +Z.
        # The old code stored BX/BY/BZ_GSE as B_R/B_T/B_N, which flips the sign of B_R and B_T and
        # therefore the polarity. V_T = -Vy is still the Earth-frame value (no +29.8 km/s correction).
        B_R, B_T, B_N = -bx, -by, bz
        return cu.frame(t, B_R=B_R, B_T=B_T, B_N=B_N, B=np.sqrt(B_R**2 + B_T**2 + B_N**2),
                        V=v, V_T=-vy, N=n, T=T)


install_module_api(OMNI(), globals())
