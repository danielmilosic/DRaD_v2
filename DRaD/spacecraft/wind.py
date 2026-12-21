"""Wind: MFI (3 s, RTN) and 3DP PESA-Low on-board proton moments (3 s, GSE -> RTN)."""
from __future__ import annotations

import numpy as np

from .. import cdfutil as cu
from .. import physics
from ._common import clean, download_spdf, gse_to_rtn, read_vars
from .base import Spacecraft, install_module_api, parse_timeframe


class Wind(Spacecraft):
    name = "wind"
    horizons_id = "-8"
    spacecraft_id = 11
    first_month = "1995-01"
    raw_root = "wind_data"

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
        download_spdf("wind/mfi/mfi_h3-rtn", self.root / "mag", start, end)
        download_spdf("wind/3dp/3dp_pm", self.root / "3dp_pm", start, end)

    def find_raw(self, t0, t1):
        return {"mag": self._ff(self.root / "mag", t0, t1),
                "plasma": self._ff(self.root / "3dp_pm", t0, t1)}

    def read_instrument(self, name, files):
        return self._read_mag(files) if name == "mag" else self._read_plasma(files)

    def _read_mag(self, files):
        t, df = read_vars(files, ["BRTN"])
        b = clean(cu.components(df["BRTN"]))
        return cu.frame(t, B_R=b[:, 0], B_T=b[:, 1], B_N=b[:, 2], B=np.linalg.norm(b, axis=1))

    def _read_plasma(self, files):
        t, df = read_vars(files, ["P_VELS", "P_DENS", "P_TEMP"])
        v = gse_to_rtn(t, clean(cu.components(df["P_VELS"])))
        n = clean(df["P_DENS"].to_numpy(float))
        T = clean(df["P_TEMP"].to_numpy(float)) * physics.EV_IN_K      # eV -> K
        vm = np.linalg.norm(v, axis=1)
        ok = (n > 0) & (T > 0) & (vm > 0)
        w = lambda a: np.where(ok, a, np.nan)
        return cu.frame(t, V_R=w(v[:, 0]), V_T=w(v[:, 1]), V_N=w(v[:, 2]), V=w(vm), N=w(n), T=w(T))


install_module_api(Wind(), globals())
