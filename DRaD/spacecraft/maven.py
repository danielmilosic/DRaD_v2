"""MAVEN: SPDF 'insitu kp-4sec' CDFs (MAG + SWIA + NGIMS + SPICE position, all MSO)."""
from __future__ import annotations

import logging
import os
import re

import numpy as np
import pandas as pd

from .. import cdfutil as cu
from .. import physics
from .base import Spacecraft, install_module_api, parse_timeframe

log = logging.getLogger(__name__)

KP_URL = "https://spdf.gsfc.nasa.gov/pub/data/maven/insitu/kp-4sec/cdfs/"
R_MARS_KM = 3398.0
SENTINEL = (-9999.0,)


def _download_file(url: str, dest) -> None:
    import requests

    part = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(part, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 16):
                fh.write(chunk)
    os.replace(part, dest)


class MAVEN(Spacecraft):
    name = "maven"
    horizons_id = "MAVEN"
    spacecraft_id = 7
    first_month = "2014-03"
    raw_root = "maven_data"
    min_file_size = 1_048_576       # smaller files are incomplete (as in the old code)
    min_quality = 0.5               # SWIA quality needed to keep the plasma values

    instruments = {
        "kp": ["B_R", "B_T", "B_N", "B", "V_R", "V_T", "V_N", "V", "N", "T", "CO2", "X", "Y", "Z", "quality"],
    }
    rms = {"kp": ["B"]}
    reference = ("kp",)

    # ------------------------------------------------------------------ download
    def download(self, timeframe):
        """One directory listing per month (the old code listed the directory tree once per day)."""
        import requests
        from bs4 import BeautifulSoup

        start, end = parse_timeframe(timeframe)
        out_dir = self.root / "maven"
        out_dir.mkdir(parents=True, exist_ok=True)
        days = pd.date_range(start, end - pd.Timedelta(days=1), freq="D")
        for (year, month), group in pd.Series(days, index=days).groupby([days.year, days.month]):
            url = f"{KP_URL}{year}/{month:02d}/"
            resp = requests.get(url, timeout=60)
            if resp.status_code != 200:
                log.warning("MAVEN directory listing failed (%s): %s", resp.status_code, url)
                continue
            latest: dict[str, str] = {}
            for a in BeautifulSoup(resp.content, "html.parser").find_all("a"):
                href = a.get("href") or ""
                m = re.search(r"_(\d{8})_", href)
                if href.endswith(".cdf") and m:
                    latest[m.group(1)] = max(href, latest.get(m.group(1), ""))   # highest version per day
            for day in group.index:
                key = day.strftime("%Y%m%d")
                if key not in latest:
                    continue
                dest = out_dir / latest[key]
                if dest.exists() and dest.stat().st_size > 0:
                    continue
                log.info("downloading %s", latest[key])
                _download_file(url + latest[key], dest)

    def find_raw(self, t0, t1):
        files = self._ff(self.root / "maven", t0, t1)
        return {"kp": [f for f in files if os.path.getsize(f) >= self.min_file_size]}

    # ------------------------------------------------------------------ reader
    def read_instrument(self, name, files):
        df = cu.read_cdf(files, ["epoch", "MAG_field_MSO", "SPICE_spacecraft_MSO", "SWIA_Hplus_density",
                                 "SWIA_Hplus_flow_velocity_MSO", "SWIA_Hplus_temperature",
                                 "SWIA_Hplus_flow_velocity_MSO_data_quality", "NGIMS_CO2_density"])
        t = cu.to_datetime_index(df["epoch"], "cdf_epoch")
        b = cu.mask_fill(cu.components(df["MAG_field_MSO"]), also=SENTINEL)
        pos = cu.mask_fill(cu.components(df["SPICE_spacecraft_MSO"]))
        v = cu.mask_fill(cu.components(df["SWIA_Hplus_flow_velocity_MSO"]), also=SENTINEL)
        n = cu.mask_fill(df["SWIA_Hplus_density"].to_numpy(float), also=SENTINEL)
        T = cu.mask_fill(df["SWIA_Hplus_temperature"].to_numpy(float), also=SENTINEL) * physics.EV_IN_K
        q = cu.mask_fill(cu.first_component(df["SWIA_Hplus_flow_velocity_MSO_data_quality"]), also=SENTINEL)
        co2 = cu.mask_fill(df["NGIMS_CO2_density"].to_numpy(float), also=SENTINEL)

        # MSO -> RTN: R = -X (towards the Sun is +X_MSO), T = -Y, N = +Z. The old code negated all three
        # velocity components (wrong sign for N) and did not convert B at all (B_R, B_T sign flipped).
        # Plasma is only kept where SWIA quality is good; the old code dropped the WHOLE row (incl. MAG).
        good = q > self.min_quality
        w = lambda a: np.where(good, a, np.nan)
        vm = w(np.linalg.norm(v, axis=1))
        return cu.frame(
            t,
            B_R=-b[:, 0], B_T=-b[:, 1], B_N=b[:, 2], B=np.linalg.norm(b, axis=1),
            V_R=w(-v[:, 0]), V_T=w(-v[:, 1]), V_N=w(v[:, 2]), V=vm, N=w(n), T=w(T),
            CO2=co2, X=pos[:, 0], Y=pos[:, 1], Z=pos[:, 2], quality=q,
        )

    # ------------------------------------------------------------------ solar-wind selection
    def apply_sw_filter(self, df, v_range=(250, 1000), vt_max=500, n_max=150, b_max=100,
                        q_min=0.99, min_alt_km=None):
        """Keep only solar-wind samples (whole row is blanked otherwise).

        Replaces the old filter_sw(), which resampled with the MAX of V, N, T and B per bin and
        then derived P and S_P from those maxima (N_max * V_max^2 is not a pressure that ever
        existed). Apply this on native data and THEN rebin, i.e. load(cadence='6h', sw_filter=True):
        you get means over solar-wind samples only. Set min_alt_km=500 for the old Halekas cut.
        """
        df = df.copy()
        keep = (df["V"].between(*v_range) & (df["V_T"] < vt_max) & (df["N"] < n_max)
                & (df["B"] < b_max) & (df["quality"] > q_min))
        if min_alt_km is not None:
            alt = np.sqrt(df["X"] ** 2 + df["Y"] ** 2 + df["Z"] ** 2) - R_MARS_KM
            keep &= alt > min_alt_km
        cols = [c for c in self.instruments["kp"] if c not in ("X", "Y", "Z")]
        cols = cols + [c for c in ("B_rms",) if c in df]
        df.loc[~keep, cols] = np.nan
        df.loc[~keep, "n_kp"] = 0
        return self.postprocess(df)


install_module_api(MAVEN(), globals())
