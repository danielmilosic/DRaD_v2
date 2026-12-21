"""ACE: MFI (16 s, GSE -> RTN), SWEPAM (64 s, RTN) and SWICS charge-state ratios, level-2 data.

SWICS comes as two datasets: SWICS 1.1 (AC_H2_SWI, 1 h) until 2011-08-21 and SWICS 2.0 (AC_H3_SW2, 2 h)
after 2011-08-23. Only values with quality flag 0 are kept.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import cdfutil as cu
from ._common import clean, download_spdf, gse_to_rtn, read_vars
from .base import Spacecraft, install_module_api, parse_timeframe


class ACE(Spacecraft):
    name = "ace"
    horizons_id = "-92"
    spacecraft_id = 8
    first_month = "1998-02"
    raw_root = "ace_data"

    instruments = {
        "mag": ["B_R", "B_T", "B_N", "B"],
        "plasma": ["V_R", "V_T", "V_N", "V", "N", "T"],
        "swics": ["O7_O6_RATIO", "C6_C5_RATIO"],
    }
    rms = {"mag": ["B"]}
    reference = ("plasma",)
    sw_limits = {"V": (0, 3000, "group")}

    def download(self, timeframe):
        start, end = parse_timeframe(timeframe)
        download_spdf("ace/mag/level_2_cdaweb/mfi_h0", self.root / "mag", start, end)
        download_spdf("ace/swepam/level_2_cdaweb/swe_h0", self.root / "swepam", start, end)
        for folder, first, stop in (("swi_h2", "1998-02-04", "2011-08-22"),      # SWICS 1.1
                                    ("sw2_h3", "2011-08-23", "2100-01-01")):     # SWICS 2.0
            a, b = max(start, pd.Timestamp(first)), min(end, pd.Timestamp(stop))
            if a < b:
                download_spdf(f"ace/swics/level_2_cdaweb/{folder}", self.root / "swics", a, b)

    def find_raw(self, t0, t1):
        return {"mag": self._ff(self.root / "mag", t0, t1),
                "plasma": self._ff(self.root / "swepam", t0, t1),
                "swics": self._ff(self.root / "swics", t0, t1)}

    def read_instrument(self, name, files):
        return getattr(self, f"_read_{name}")(files)

    def _read_mag(self, files):
        t, df = read_vars(files, ["BGSEc"])
        b = gse_to_rtn(t, clean(cu.components(df["BGSEc"])))
        return cu.frame(t, B_R=b[:, 0], B_T=b[:, 1], B_N=b[:, 2], B=np.linalg.norm(b, axis=1))

    def _read_plasma(self, files):
        t, df = read_vars(files, ["V_RTN", "Vp", "Np", "Tpr"])
        v = clean(cu.components(df["V_RTN"]))
        vm, n, T = (clean(df[c].to_numpy(float)) for c in ("Vp", "Np", "Tpr"))
        ok = vm > 0
        w = lambda a: np.where(ok, a, np.nan)
        return cu.frame(t, V_R=w(v[:, 0]), V_T=w(v[:, 1]), V_N=w(v[:, 2]), V=w(vm), N=w(n), T=w(T))  # Tpr in K

    def _read_swics(self, files):
        t, df = read_vars(files, ["O7to6", "O7to6_qual", "C6to5", "C6to5_qual"])

        def ratio(name):
            r = clean(df[name].to_numpy(float))
            good = (df[f"{name}_qual"].to_numpy() == 0) & (r > 0)
            return np.where(good, r, np.nan)

        return cu.frame(t, O7_O6_RATIO=ratio("O7to6"), C6_C5_RATIO=ratio("C6to5"))


install_module_api(ACE(), globals())
