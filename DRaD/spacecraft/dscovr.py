"""DSCOVR: fluxgate magnetometer (1 s, RTN) and Faraday cup (1 min, GSE -> RTN). No electron data."""
from __future__ import annotations

import numpy as np

from .. import cdfutil as cu
from ._common import clean, download_spdf, gse_to_rtn, read_vars
from .base import Spacecraft, install_module_api, parse_timeframe

_PROTON_KG, _K_B = 1.67262192e-27, 1.380649e-23


class DSCOVR(Spacecraft):
    name = "dscovr"
    horizons_id = "-78"
    spacecraft_id = 9
    first_month = "2015-06"
    raw_root = "dscovr_data"

    instruments = {
        "mag": ["B_R", "B_T", "B_N", "B"],
        "plasma": ["V_R", "V_T", "V_N", "V", "N", "T"],
    }
    rms = {"mag": ["B"]}
    reference = ("plasma",)
    streaming = ("mag",)
    sw_limits = {"V": (0, 3000, "group")}

    def download(self, timeframe):
        start, end = parse_timeframe(timeframe)
        download_spdf("dscovr/h0/mag", self.root / "mag", start, end)
        download_spdf("dscovr/h1/faraday_cup", self.root / "faraday_cup", start, end)

    def find_raw(self, t0, t1):
        return {"mag": self._ff(self.root / "mag", t0, t1),
                "plasma": self._ff(self.root / "faraday_cup", t0, t1)}

    def read_instrument(self, name, files):
        return self._read_mag(files) if name == "mag" else self._read_plasma(files)

    def _read_mag(self, files):
        t, df = read_vars(files, ["B1RTN"])
        b = clean(cu.components(df["B1RTN"]))
        return cu.frame(t, B_R=b[:, 0], B_T=b[:, 1], B_N=b[:, 2], B=np.linalg.norm(b, axis=1))

    def _read_plasma(self, files):
        t, df = read_vars(files, ["V_GSE", "Np", "THERMAL_SPD"])
        v = gse_to_rtn(t, clean(cu.components(df["V_GSE"])))
        n = clean(df["Np"].to_numpy(float))
        wth = clean(df["THERMAL_SPD"].to_numpy(float))                 # most probable speed, km/s
        T = _PROTON_KG * (wth * 1e3) ** 2 / (2 * _K_B)
        vm = np.linalg.norm(v, axis=1)
        ok = (n > 0) & (T > 0) & (vm > 0)
        w = lambda a: np.where(ok, a, np.nan)
        return cu.frame(t, V_R=w(v[:, 0]), V_T=w(v[:, 1]), V_N=w(v[:, 2]), V=w(vm), N=w(n), T=w(T))


install_module_api(DSCOVR(), globals())
