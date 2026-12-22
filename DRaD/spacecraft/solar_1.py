"""SOLAR-1 (formerly SWFO-L1): MAG and SWiPS from NOAA NCEI.

mag    : NCEI HAPI dataset mag-l3_solar1, 1-min averaged B in GSM (CSV, one file per day)
plasma : SWiPS L2 proton moments, ~60 s sweeps, GSM (gzipped netCDF, NOAA archive bucket)
Both are converted GSM -> GSE -> RTN.

The addresses and variable names follow the open-source reader in github.com/connordimarco/MIDL

Two things to know about SWiPS (provisional data):
  * only the "_uncorr" moments are populated (the "_corr" set was all fill as of 2026-10);
  * MIDL's comparison with Wind (2026-06-09..19) found Uz opposite in sign and Uy offset by about +22 km/s.
    V_T and V_N are therefore NaN unless KEEP_TRANSVERSE_V is True. V_R and V are kept.
"""
from __future__ import annotations

import gzip
import logging
import re
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from .. import cdfutil as cu
from ._common import clean, fetch, gse_to_rtn
from .base import Spacecraft, install_module_api, parse_timeframe

log = logging.getLogger(__name__)

ARCHIVE = "https://archive.data.noaa.gov/satellite-spaceweather"
HAPI = "https://www.ncei.noaa.gov/cloud-access/space-weather-portal/api/v1/hapi/data"
MAG_DATASET = "mag-l3_solar1"
MAG_PARAMS = ("b_gsm_min_x", "b_gsm_min_y", "b_gsm_min_z")
SWIPS_PREFIX = "SWFO/SOLAR-1/SWIPS/swips-l2"

KEEP_TRANSVERSE_V = False
SWIPS_EPOCH = pd.Timestamp("1958-01-01")        # sweep_mid_time: microseconds since then, incl. leap seconds
TAI_MINUS_UTC = pd.Timedelta(seconds=37)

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
        start, end = parse_timeframe(timeframe)
        download_mag(self.root / "mag", start, end)
        download_archive(SWIPS_PREFIX, self.root / "swips", start, end, "solar_1 swips")

    def find_raw(self, t0, t1):
        def find(sub, pattern):
            out = []
            for f in sorted((self.root / sub).glob(pattern)):
                m = re.search(r"(?<!\d)(20\d{6})", f.name)      # first date in the name = data start
                if m and t0.replace("-", "") <= m.group(1) <= t1.replace("-", ""):
                    out.append(str(f))
            return out

        return {"mag": find("mag", "*.csv"), "plasma": find("swips", "*.nc*")}

    def read_instrument(self, name, files):
        if name == "mag":
            t, gsm = read_mag_gsm(files)
            b = gse_to_rtn(t, gsm_to_gse(t, gsm))
            return cu.frame(t, B_R=b[:, 0], B_T=b[:, 1], B_N=b[:, 2], B=np.linalg.norm(b, axis=1))

        chunks = []
        for f in files:
            try:
                chunks.append(read_swips(f))
            except (OSError, KeyError, ValueError) as exc:
                log.warning("SKIPPING solar_1 SWiPS file %s: %s", f, exc)
        if not chunks:
            raise ValueError("solar_1: no readable SWiPS file")
        df = pd.concat(chunks).sort_index()
        df = df[~df.index.duplicated()]
        t = df.index
        v = gse_to_rtn(t, gsm_to_gse(t, df[["x", "y", "z"]].to_numpy()))
        vt, vn = (v[:, 1], v[:, 2]) if KEEP_TRANSVERSE_V else (np.full(len(t), np.nan),) * 2
        return cu.frame(t, V_R=v[:, 0], V_T=vt, V_N=vn, V=np.linalg.norm(v, axis=1),
                        N=df["N"].to_numpy(), T=df["T"].to_numpy())


# ---------------------------------------------------------------------------- coordinates
def gsm_to_gse(t: pd.DatetimeIndex, v: np.ndarray) -> np.ndarray:
    """(n, 3) GSM -> GSE: rotation about X by the angle of the dipole axis (IGRF 2025 pole, 80.8 N 72.8 W)."""
    d = np.asarray((pd.DatetimeIndex(t) - pd.Timestamp("2000-01-01 12:00")) / pd.Timedelta(days=1), float)
    g = np.deg2rad(357.529 + 0.98560028 * d)
    lon = np.deg2rad(280.459 + 0.98564736 * d + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))   # Sun, ecliptic
    eps = np.deg2rad(23.439 - 3.6e-7 * d)
    lat = np.deg2rad(80.8)
    ra = np.deg2rad(280.46061837 + 360.98564736629 * d - 72.8)                                # GMST + pole lon
    x, y, z = np.cos(lat) * np.cos(ra), np.cos(lat) * np.sin(ra), np.full_like(d, np.sin(lat))
    ye, ze = y * np.cos(eps) + z * np.sin(eps), -y * np.sin(eps) + z * np.cos(eps)            # ecliptic
    psi = np.arctan2(-x * np.sin(lon) + ye * np.cos(lon), ze)
    c, s = np.cos(psi), np.sin(psi)
    return np.stack([v[:, 0], c * v[:, 1] + s * v[:, 2], -s * v[:, 1] + c * v[:, 2]], axis=1)


# ---------------------------------------------------------------------------- download
def archive_list(prefix: str) -> list[str]:
    """All object keys below prefix (the NOAA archive is an S3 bucket)."""
    import requests

    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        r = requests.get(ARCHIVE, params=params, timeout=60)
        r.raise_for_status()
        xml = ElementTree.fromstring(r.content)
        keys += [e.text for e in xml.iter() if e.tag.endswith("}Key") or e.tag == "Key"]
        token = next((e.text for e in xml.iter() if e.tag.endswith("NextContinuationToken")), None)
        if not token:
            return keys


def download_archive(prefix: str, out_dir, start: pd.Timestamp, end: pd.Timestamp, label: str) -> None:
    """Daily netCDF files of <prefix>/<YYYY>/<MM>/ for [start, end); only the latest processing of each day."""
    latest: dict[str, tuple] = {}
    for month in pd.period_range(start, end - pd.Timedelta(nanoseconds=1), freq="M"):
        for key in archive_list(f"{prefix}/{month.year}/{month.month:02d}/"):
            m = re.search(r"_s(\d{8})T.*?(?:_p(\d{8}T\d+)Z?.*)?\.nc(\.gz)?$", key)
            if not m:
                continue
            day, version = m.group(1), (m.group(2) or "", key)
            if start.normalize() <= pd.to_datetime(day, format="%Y%m%d") < end:
                latest[day] = max(version, latest.get(day, ("", "")))
    out_dir.mkdir(parents=True, exist_ok=True)
    fetch([(f"{ARCHIVE}/{key}", out_dir / key.rsplit("/", 1)[-1]) for _, (_, key) in sorted(latest.items())],
          label)


def download_mag(out_dir, start: pd.Timestamp, end: pd.Timestamp) -> None:
    """One CSV per complete day. The running day is left out so no partial file is ever kept."""
    import requests

    out_dir.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    for day in pd.date_range(start.normalize(), min(end, today), freq="D", inclusive="left"):
        dest = out_dir / f"solar1_mag_{day:%Y%m%d}.csv"
        if dest.exists() and dest.stat().st_size > 0:
            continue
        r = requests.get(HAPI, timeout=120, params={
            "dataset": MAG_DATASET, "parameters": ",".join(MAG_PARAMS), "format": "csv",
            "start": f"{day:%Y-%m-%dT%H:%M:%SZ}", "stop": f"{day + pd.Timedelta(days=1):%Y-%m-%dT%H:%M:%SZ}"})
        if r.status_code != 200 or not re.search(r"^\d{4}-", r.text, re.M):
            log.warning("solar_1 mag: no data for %s (HTTP %s)", day.date(), r.status_code)
            continue
        part = dest.with_name(dest.name + ".part")
        part.write_text(r.text)
        part.replace(dest)
        log.info("solar_1 mag: saved %s", dest.name)


# ---------------------------------------------------------------------------- read
def read_mag_gsm(files):
    """HAPI CSV files (with or without header line) -> (times, (n, 3) B_GSM)."""
    frames = []
    for f in files:
        df = pd.read_csv(f, header=None, names=["time", "x", "y", "z"], comment="#")
        frames.append(df[df["time"].astype(str).str.match(r"\d{4}-")])
    df = pd.concat(frames)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("time"), utc=True)).tz_localize(None).as_unit("ns")
    df = df[~df.index.duplicated()].sort_index().astype(float)
    return df.index, clean(df.to_numpy())


def open_nc(path):
    """netCDF4 Dataset from a .nc or .nc.gz file."""
    from netCDF4 import Dataset

    if str(path).endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return Dataset("inmemory", memory=f.read())
    return Dataset(path)


def nc_values(ds, name) -> np.ndarray:
    if name not in ds.variables:
        raise KeyError(f"{name!r} not in file; variables are {list(ds.variables)}")
    return np.ma.filled(np.ma.asarray(ds.variables[name][:]).astype(float), np.nan)


def read_swips(path) -> pd.DataFrame:
    """One SWiPS L2 file -> GSM moments; whole sweeps with a flag or an implausible value are NaN."""
    with open_nc(path) as ds:
        us = nc_values(ds, "sweep_mid_time")
        v = nc_values(ds, "proton_v_uncorr_gsm")
        n = nc_values(ds, "proton_n_uncorr")
        T = nc_values(ds, "proton_t_uncorr")                         # K
        flags = nc_values(ds, "flags") if "flags" in ds.variables else np.zeros(len(n))
    t = pd.DatetimeIndex(SWIPS_EPOCH + pd.to_timedelta(us, unit="us") - TAI_MINUS_UTC).as_unit("ns")
    # fills are -9999.99, which the file's _FillValue (-9999) does not catch
    ok = ((flags == 0) & np.all(np.abs(v) < 3000, axis=1) & (n > 0) & (n < 200) & (T > 0) & (T < 1e8))
    df = pd.DataFrame({"x": v[:, 0], "y": v[:, 1], "z": v[:, 2], "N": n, "T": T}, index=t)
    df[~ok] = np.nan
    return df[df.index.notna()]



install_module_api(Solar1(), globals())