"""Parker Solar Probe: FIELDS (B), SWEAP/SPI (ion moments), SWEAP/SPC (density)."""
from __future__ import annotations

import os

import numpy as np

from .. import cdfutil as cu
from .. import physics
from .base import Spacecraft, fmt, install_module_api, parse_timeframe

# FIELDS products. 'mag_RTN' is what the old code used (full resolution, huge).
# The other two are far smaller. Their pyspedas datatype / CDF variable names are
# written from memory: check them once with `cdfdump` on a downloaded file.
FIELDS_PRODUCTS = {
    "mag_RTN": dict(datatype="mag_RTN", include="mag_rtn_", exclude=("_4_sa", "_1min"),
                    epoch="epoch_mag_RTN", var="psp_fld_l2_mag_RTN"),
    "mag_RTN_4_Sa_per_Cyc": dict(datatype="mag_rtn_4_per_cycle", include="mag_rtn_4_sa", exclude=(),
                                 epoch="epoch_mag_RTN_4_Sa_per_Cyc", var="psp_fld_l2_mag_RTN_4_Sa_per_Cyc"),
    "mag_RTN_1min": dict(datatype="mag_rtn_1min", include="mag_rtn_1min", exclude=(),
                         epoch="epoch_mag_RTN_1min", var="psp_fld_l2_mag_RTN_1min"),
}


class PSP(Spacecraft):
    name = "psp"
    horizons_id = "PSP"
    spacecraft_id = 1
    first_month = "2018-10"
    raw_root = "psp_data"
    coord_step = "10min"          # perihelion: ~6 deg/h in longitude, a cubic through 10 min points is plenty

    instruments = {
        "mag": ["B_R", "B_T", "B_N", "B"],
        "spi": ["V_R", "V_T", "V_N", "V", "T", "N_SPI"],
        "spc": ["N_SPC"],
    }
    rms = {"mag": ["B"]}
    reference = ("spi", "spc")
    streaming = ("mag",)

    # Old cuts, now optional (load(..., sw_filter=True)) instead of baked in.
    # NB: DENS > 1000 and V < 200 km/s are real near perihelion.
    sw_limits = {"V": (200, 850, "group"), "N_SPI": (0, 1000, "group")}

    fields_product = "mag_RTN"    # switch to "mag_RTN_4_Sa_per_Cyc" to cut I/O by ~60x

    # ------------------------------------------------------------------ download / find
    def download(self, timeframe):
        import pyspedas

        start, end = parse_timeframe(timeframe)
        tr = [fmt(start), fmt(end)]
        pyspedas.projects.psp.fields(trange=tr, time_clip=True, datatype=FIELDS_PRODUCTS[self.fields_product]["datatype"],
                            get_support_data=True, downloadonly=True, level="l2")
        pyspedas.projects.psp.spi(trange=tr, time_clip=True, get_support_data=True, downloadonly=True,
                         datatype="sf00_l3_mom")
        pyspedas.projects.psp.spc(trange=tr, downloadonly=True, datatype="l3i")

    def find_raw(self, t0, t1):
        p = FIELDS_PRODUCTS[self.fields_product]
        fields = [f for f in self._ff(self.root / "fields", t0, t1)
                  if p["include"] in os.path.basename(f).lower()
                  and not any(x in os.path.basename(f).lower() for x in p["exclude"])]
        return {
            "mag": fields,
            "spi": self._ff(self.root / "sweap" / "spi", t0, t1),
            "spc": self._ff(self.root / "sweap" / "spc", t0, t1),
        }

    # ------------------------------------------------------------------ readers
    def read_instrument(self, name, files):
        return getattr(self, f"_read_{name}")(files)

    def _read_mag(self, files):
        p = FIELDS_PRODUCTS[self.fields_product]
        df = cu.read_cdf(files, [p["epoch"], p["var"]])
        t = cu.to_datetime_index(df[p["epoch"]], "cdf_tt2000")
        b = cu.mask_fill(cu.components(df[p["var"]]))
        # |B| at FULL resolution; the mean of |B| and the rms of |B| are then binned
        return cu.frame(t, B_R=b[:, 0], B_T=b[:, 1], B_N=b[:, 2], B=np.linalg.norm(b, axis=1))

    def _read_spi(self, files):
        df = cu.read_cdf(files, ["Time", "VEL_RTN_SUN", "DENS", "TEMP"])
        t = cu.to_datetime_index(df["Time"], "unix")
        v = cu.mask_fill(cu.components(df["VEL_RTN_SUN"]))
        n = cu.mask_fill(df["DENS"])
        T = cu.mask_fill(df["TEMP"]) * physics.EV_IN_K          # eV -> K
        vm = np.linalg.norm(v, axis=1)
        # physical validity only (fill, non-positive); science cuts live in sw_limits.
        # TODO: also use SPI's quality flag once you have checked its semantics.
        ok = (n > 0) & (T > 0) & (vm > 0)
        w = lambda a: np.where(ok, a, np.nan)
        return cu.frame(t, V_R=w(v[:, 0]), V_T=w(v[:, 1]), V_N=w(v[:, 2]), V=w(vm), T=w(T), N_SPI=w(n))

    def _read_spc(self, files):
        df = cu.read_cdf(files, ["Epoch", "np_moment"])
        t = cu.to_datetime_index(df["Epoch"], "cdf_tt2000")
        n = cu.mask_fill(df["np_moment"])
        return cu.frame(t, N_SPC=np.where(n > 0, n, np.nan))

    def finalize(self, df):
        """N = SPC density where available, else SPI. N_SRC records which (1=SPC, 2=SPI, 0=none).

        SPC is more reliable near perihelion (SPI's FOV misses the core), but then V/T from
        SPI and N from SPC come from two calibrations. Check N_SRC before trusting S_P / pressures.
        """
        spc, spi = df["N_SPC"], df["N_SPI"]
        df["N"] = spc.where(spc.notna(), spi)
        df["N_SRC"] = np.where(spc.notna(), 1, np.where(spi.notna(), 2, 0))
        return df


install_module_api(PSP(), globals())
