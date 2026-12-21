"""STEREO-A: IMPACT/MAG (RTN) and PLASTIC level-2 proton moments."""
from __future__ import annotations

import numpy as np

from .. import cdfutil as cu
from .base import Spacecraft, fmt, install_module_api, parse_timeframe


class STEREOA(Spacecraft):
    name = "stereo_a"
    horizons_id = "Ahead"
    spacecraft_id = 4
    first_month = "2007-01"
    raw_root = "stereo_data"

    instruments = {
        "mag": ["B_R", "B_T", "B_N", "B"],
        "plasma": ["V_R", "V_T", "V_N", "V", "N", "T"],
    }
    rms = {"mag": ["B"]}
    reference = ("plasma",)
    sw_limits = {"V": (0, 3000, "group")}

    def download(self, timeframe):
        import pyspedas

        start, end = parse_timeframe(timeframe)
        tr = [fmt(start), fmt(end)]
        pyspedas.projects.stereo.mag(trange=tr, time_clip=True, get_support_data=True, downloadonly=True)
        pyspedas.projects.stereo.plastic(trange=tr, time_clip=True, get_support_data=True, level="l2",
                                datatype="1min", downloadonly=True)

    def find_raw(self, t0, t1):
        return {
            "mag": self._ff(self.root / "impact" / "level1" / "ahead", t0, t1),
            "plasma": self._ff(self.root / "plastic" / "level2" / "Protons"
                               / "Derived_from_1D_Maxwellian" / "ahead", t0, t1),
        }

    def read_instrument(self, name, files):
        return self._read_mag(files) if name == "mag" else self._read_plasma(files)

    def _read_mag(self, files):
        df = cu.read_cdf(files, ["epoch", "BFIELD"])
        t = cu.to_datetime_index(df["epoch"], "cdf_epoch")
        b = cu.mask_fill(cu.components(df["BFIELD"]))
        b[np.abs(b) > 1e3] = np.nan                      # old code: anything below -1000 is fill/garbage
        return cu.frame(t, B_R=b[:, 0], B_T=b[:, 1], B_N=b[:, 2], B=np.linalg.norm(b, axis=1))

    def _read_plasma(self, files):
        df = cu.read_cdf(files, ["epoch", "proton_bulk_speed", "proton_number_density", "proton_temperature",
                                 "proton_Vr_RTN", "proton_Vt_RTN", "proton_Vn_RTN"])
        t = cu.to_datetime_index(df["epoch"], "cdf_epoch")
        g = lambda c: cu.mask_fill(df[c].to_numpy(float))
        v, n, T = g("proton_bulk_speed"), g("proton_number_density"), g("proton_temperature")
        ok = (v > 0) & (n > 0) & (T > 0)                 # old code required V > 0 for the whole row
        w = lambda a: np.where(ok, a, np.nan)
        return cu.frame(t, V_R=w(g("proton_Vr_RTN")), V_T=w(g("proton_Vt_RTN")), V_N=w(g("proton_Vn_RTN")),
                        V=w(v), N=w(n), T=w(T))          # PLASTIC temperature is already in K


install_module_api(STEREOA(), globals())
