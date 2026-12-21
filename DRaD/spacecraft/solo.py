"""Solar Orbiter: SWA/PAS ground moments (L2), SWA/HIS composition (L3), MAG (RTN)."""
from __future__ import annotations

import logging
import tarfile
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

from .. import cdfutil as cu
from .. import config, physics
from .base import Spacecraft, fmt, install_module_api, parse_timeframe

log = logging.getLogger(__name__)


class SOLO(Spacecraft):
    name = "solo"
    horizons_id = "Solar Orbiter"
    spacecraft_id = 2
    first_month = "2020-02"
    raw_root = "solar_orbiter_data"
    coord_step = "10min"

    instruments = {
        "swa": ["V_R", "V_T", "V_N", "V", "N", "T"],
        "mag": ["B_R", "B_T", "B_N", "B"],
        "his": ["O7_O6_RATIO", "C6_C5_RATIO"],
    }
    rms = {"mag": ["B"]}
    reference = ("swa",)
    streaming = ("mag",)
    sw_limits = {"V": (0, 3000, "group")}

    def download(self, timeframe):
        import pyspedas

        start, end = parse_timeframe(timeframe)
        tr = [fmt(start), fmt(end)]
        pyspedas.projects.solo.swa(trange=tr, time_clip=True, level="l2", datatype="pas-grnd-mom",
                          get_support_data=True, downloadonly=True)
        pyspedas.projects.solo.swa(trange=tr, time_clip=False, level="l3", datatype="his-comp-10min",
                          get_support_data=True, downloadonly=True)
        pyspedas.projects.solo.mag(trange=tr, time_clip=True, get_support_data=True, downloadonly=True)

    def find_raw(self, t0, t1):
        return {
            "swa": self._ff(self.root / "swa" / "science" / "l2", t0, t1),
            "his": self._ff(self.root / "swa" / "science" / "l3", t0, t1),
            "mag": self._ff(self.root / "mag", t0, t1),
        }

    def read_instrument(self, name, files):
        return getattr(self, f"_read_{name}")(files)

    def _read_swa(self, files):
        # The old code also read P_RTN and stored |P_RTN| as 'P'; that was always overwritten later
        # (and a pressure-tensor norm is not a pressure), so it is gone. Pressures come from physics.py.
        df = cu.read_cdf(files, ["Epoch", "V_RTN", "N", "T"])
        t = cu.to_datetime_index(df["Epoch"], "cdf_tt2000")
        v = cu.mask_fill(cu.components(df["V_RTN"]))
        n = cu.mask_fill(df["N"].to_numpy(float))
        T = cu.mask_fill(df["T"].to_numpy(float)) * physics.EV_IN_K     # eV -> K
        vm = np.linalg.norm(v, axis=1)
        ok = (n > 0) & (T > 0) & (vm > 0)
        w = lambda a: np.where(ok, a, np.nan)
        return cu.frame(t, V_R=w(v[:, 0]), V_T=w(v[:, 1]), V_N=w(v[:, 2]), V=w(vm), N=w(n), T=w(T))

    def _read_mag(self, files):
        df = cu.read_cdf(files, ["Epoch", "B_RTN"])
        t = cu.to_datetime_index(df["Epoch"], "cdf_tt2000")
        b = cu.mask_fill(cu.components(df["B_RTN"]))
        return cu.frame(t, B_R=b[:, 0], B_T=b[:, 1], B_N=b[:, 2], B=np.linalg.norm(b, axis=1))

    def _read_his(self, files):
        df = cu.read_cdf(files, ["EPOCH", "O7_O6_RATIO", "C6_C5_RATIO"])
        t = cu.to_datetime_index(df["EPOCH"], "cdf_tt2000")
        o = cu.mask_fill(df["O7_O6_RATIO"].to_numpy(float))
        c = cu.mask_fill(df["C6_C5_RATIO"].to_numpy(float))
        ok = o > 0                                     # old code: drop rows with O7/O6 <= 0
        return cu.frame(t, O7_O6_RATIO=np.where(ok, o, np.nan), C6_C5_RATIO=np.where(ok, c, np.nan))


def download_ll(start: str, end: str, out_dir=None) -> None:
    """SWA low-latency files from SOAR.

    Fixed from the old version: the date loop used to sit inside the per-day function
    (infinite recursion) and the output path was hardcoded. NOTE: reduce() does not
    support low-latency files; the old `reduce(ll=True)` referenced undefined variables
    (dir_swa, his_files, mag_files) and never ran.
    """
    import requests

    out_dir = Path(out_dir) if out_dir else config.ROOT / "solar_orbiter_data" / "swa_lowlatency"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = "https://soar.esac.esa.int/soar-sl-tap/data"
    for day in pd.date_range(start, end, freq="D"):
        ymd = day.strftime("%Y%m%d")
        query = ("SELECT filepath, filename FROM soar.v_ll_data_item "
                 f"WHERE data_item_id LIKE 'solo_LL%_swa-%_{ymd}%'")
        url = f"{base}?product_type=LOW_LATENCY&retrieval_type=PRODUCT&QUERY={urllib.parse.quote_plus(query)}"
        resp = requests.get(url, timeout=300)
        if resp.status_code != 200 or len(resp.content) <= 100:
            log.warning("%s: no low-latency data (HTTP %s)", ymd, resp.status_code)
            continue
        tar_path = out_dir / f"swa_LL_{ymd}.tar"
        tar_path.write_bytes(resp.content)
        try:
            with tarfile.open(tar_path) as tar:
                try:
                    tar.extractall(out_dir, filter="data")      # Python >= 3.12
                except TypeError:
                    tar.extractall(out_dir)
            log.info("%s: downloaded and extracted (%.1f MB)", ymd, len(resp.content) / 1e6)
        except tarfile.ReadError:
            log.warning("%s: response was not a tar archive", ymd)


install_module_api(SOLO(), globals())
