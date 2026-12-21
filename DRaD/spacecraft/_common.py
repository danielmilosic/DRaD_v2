"""Shared helpers for the L1 and STEREO-B readers: SPDF download, CDF reading, GSE -> RTN."""
from __future__ import annotations

import logging
import re
import time
from urllib.parse import urljoin

import numpy as np
import pandas as pd

from .. import cdfutil as cu

log = logging.getLogger(__name__)

SPDF = "https://spdf.gsfc.nasa.gov/pub/data/"


def download_spdf(path: str, out_dir, start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Daily CDFs of <SPDF>/<path>/<year>/ for [start, end); only the latest version of each day."""
    import requests
    from bs4 import BeautifulSoup

    out_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for year in range(start.year, (end - pd.Timedelta(nanoseconds=1)).year + 1):
        url = f"{SPDF}{path}/{year}/"
        log.info("%s: looking for files of %d", path, year)
        resp = requests.get(url, timeout=60)
        if resp.status_code != 200:
            log.warning("SPDF listing failed (%s): %s", resp.status_code, url)
            continue
        latest: dict[str, str] = {}
        for a in BeautifulSoup(resp.content, "html.parser").find_all("a"):
            href = a.get("href") or ""
            m = re.search(r"_(\d{8})_v\d+\.cdf$", href, re.I)
            if m:
                latest[m.group(1)] = max(href, latest.get(m.group(1), ""))
        todo += [(urljoin(url, href), out_dir / href) for day, href in sorted(latest.items())
                 if start.normalize() <= pd.to_datetime(day, format="%Y%m%d") < end]
    fetch(todo, path)


def fetch(todo: list, label: str) -> None:
    """Download [(url, destination), ...], skipping files already on disk and reporting progress."""
    import requests

    new = [(u, d) for u, d in todo if not (d.exists() and d.stat().st_size > 0)]
    if not todo:
        log.warning("%s: no files found for this period", label)
        return
    log.info("%s: %d file(s) found, %d already on disk, %d to download",
             label, len(todo), len(todo) - len(new), len(new))
    total, t0 = 0.0, time.monotonic()
    for i, (url, dest) in enumerate(new, 1):
        log.info("  [%d/%d] downloading %s ...", i, len(new), dest.name)
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        part = dest.with_name(dest.name + ".part")     # no truncated CDF after an interruption
        part.write_bytes(r.content)
        part.replace(dest)
        total += len(r.content) / 1e6
        log.info("  [%d/%d] done (%.1f MB)", i, len(new), len(r.content) / 1e6)
    if new:
        log.info("%s: finished, %.1f MB in %.0f s", label, total, time.monotonic() - t0)


def to_times(values, kind: str) -> pd.DatetimeIndex:
    """CDF_EPOCH / TT2000 variables, or plain numbers holding Unix seconds (Wind 3DP)."""
    if kind in ("CDF_EPOCH", "CDF_TIME_TT2000"):
        return cu.to_datetime_index(values, "cdf_tt2000" if "TT2000" in kind else "cdf_epoch")
    sec = np.array(values, dtype=float).ravel()
    sec[~((sec > 0) & (sec < 1e10))] = np.nan                  # fill values -> NaT
    good = sec[np.isfinite(sec)]
    if good.size and np.median(good) < 5e8:                    # before 1985: not Unix seconds
        raise ValueError(f"unknown time format ({kind}), first values {good[:3]}")
    return pd.DatetimeIndex(pd.to_datetime(sec, unit="s")).as_unit("ns")


def read_vars(files: list[str], names: list[str]):
    """-> (times, DataFrame). The time variable and its CDF type are taken from the first variable's DEPEND_0."""
    import cdflib

    cdf = cdflib.CDF(files[0])
    tvar = cdf.varattsget(names[0]).get("DEPEND_0", "Epoch")
    kind = str(cdf.varinq(tvar).Data_Type_Description)
    df = cu.read_cdf(files, [tvar, *names])
    return to_times(df[tvar], kind), df


def clean(a) -> np.ndarray:
    """Fill values -> NaN."""
    a = np.array(cu.mask_fill(a), dtype=float)
    a[a <= -9999] = np.nan
    return a


def gse_to_rtn(t: pd.DatetimeIndex, v: np.ndarray) -> np.ndarray:
    """(n, 3) GSE vectors -> RTN, for spacecraft near L1.

    R is taken along the Sun-Earth line (the spacecraft's offset from it is neglected); T and N use the
    solar rotation axis (inclination 7.25 deg), so the yearly tilt between GSE and RTN is included.
    """
    d = np.asarray((pd.DatetimeIndex(t) - pd.Timestamp("2000-01-01 12:00")) / pd.Timedelta(days=1), float)
    g = np.deg2rad(357.529 + 0.98560028 * d)
    lon = np.deg2rad(280.459 + 0.98564736 * d + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))   # Sun, ecliptic
    node = np.deg2rad(73.6667 + 1.3958 * (d / 36525 + 1.5))
    inc = np.deg2rad(7.25)
    ax, ay, az = np.sin(inc) * np.sin(node), -np.sin(inc) * np.cos(node), np.cos(inc)
    axis = np.stack([ax * np.cos(lon) + ay * np.sin(lon),
                     -ax * np.sin(lon) + ay * np.cos(lon),
                     np.full_like(lon, az)], axis=1)
    r = np.tile([-1.0, 0.0, 0.0], (len(d), 1))
    tt = np.cross(axis, r)
    tt /= np.linalg.norm(tt, axis=1, keepdims=True)
    n = np.cross(r, tt)
    return np.stack([np.sum(v * e, axis=1) for e in (r, tt, n)], axis=1)
