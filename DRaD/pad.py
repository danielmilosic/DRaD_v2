"""Electron pitch-angle distributions (PAD): download -> read -> save, separate from the plasma products.

Output (one file per spacecraft, month and cadence, in a pad/ folder inside the cadence folder):

    reduced_data/<spacecraft>/native/pad/<spacecraft>_<YYYY-MM>.parquet   (native instrument cadence)
    reduced_data/<spacecraft>/6min/pad/<spacecraft>_<YYYY-MM>.parquet     (rebinned from native, like the plasma products)

Index  : Time (one row per PAD sample / per bin centre for rebinned products)
Columns: flux         flattened (n_pa * n_energy) float32 array, C order, i.e. reshape(n_pa, n_energy)
         energy       (n_energy,) array of energy-bin centres for that sample (units in metadata)
         pitch_angle  (n_pa,)     array of pitch-angle-bin centres for that sample (deg)
         n_samples    (rebinned products only) number of native samples averaged into the bin
File metadata (storage.read_meta): n_pa, n_energy, dims, units, source variables, skipped files ...
Use load()/unpack() to get arrays shaped (time, pitch_angle, energy).

Instruments (electron PAD products):
    psp       SWEAP/SPAN-E   L3 spe_sf0_pad
    solo      SWA/EAS        eas-padc (L2, falls back to L1)
    stereo_a  IMPACT/SWEA    pad (L1)
    maven     SWEA           L2 svypad
    stereo_b  IMPACT/SWEA    pad (L2), data end 2014-09
    wind      3DP EESA-Low   elpd
Not supported: omni, dscovr (no electron data), solar_1 (no electron PAD product used here),
ace (SWEPAM-E pitch angles are ASCII files at one energy, not CDF).

CDF variable names are matched by candidate lists and then by name patterns; the names actually
used are stored in the file metadata. Check them once per spacecraft (see PadSpec.*_vars).

Usage:  python -m DRaD.pad psp 2019-01 2019-03 [--cadences 6min 1h] [--overwrite] [--keep-raw]
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import cdfutil as cu
from . import config, pipeline, storage
from .resample import parse_cadence, regular_grid
from .spacecraft.base import fmt, parse_timeframe

log = logging.getLogger(__name__)

_TIME_TYPES = {"CDF_EPOCH": "cdf_epoch", "CDF_TIME_TT2000": "cdf_tt2000"}


# ---------------------------------------------------------------------------- specs
@dataclass
class PadSpec:
    spacecraft: str
    instrument: str
    first_month: str
    raw_dir: str                                  # below <spacecraft>.root
    time_vars: tuple = ("Epoch", "epoch", "EPOCH")
    flux_vars: tuple = ()
    energy_vars: tuple = ()
    pa_vars: tuple = ()
    flux_axes: tuple = ("pitch_angle", "energy")  # order of the two non-time axes in the file
    file_filter: str = ""                         # regex on the file name
    notes: str = ""
    extra: dict = field(default_factory=dict)


SPECS = {
    "psp": PadSpec("psp", "SWEAP/SPAN-E", "2018-10", "sweap/spe/l3/spe_sf0_pad",
                   flux_vars=("EFLUX_VS_PA_E",), energy_vars=("ENERGY_VALS",), pa_vars=("PITCHANGLE",),
                   notes="L3 survey PAD, energy flux"),
    "solo": PadSpec("solo", "SWA/EAS", "2020-02", "pad",
                    flux_vars=("SWA_EAS_PAD_Data", "SWA_EAS_BM_Data"),
                    energy_vars=("SWA_EAS_ENERGY", "Energy"), pa_vars=("SWA_EAS_PAD_PA", "PitchAngle"),
                    notes="eas-padc; files moved to <raw_root>/pad so the plasma finder never sees them"),
    "stereo_a": PadSpec("stereo_a", "IMPACT/SWEA", "2007-01", "ahead/l1/impact/swea_pad",
                        flux_vars=("PAD_Data", "PAD"), energy_vars=("Energy", "ENERGY"),
                        pa_vars=("PitchAngle", "PITCH_ANGLE", "PA"), notes="L1 PAD"),
    "maven": PadSpec("maven", "SWEA", "2014-10", "swea/svypad",
                     time_vars=("epoch", "Epoch"), flux_vars=("diff_en_fluxes",),
                     energy_vars=("energy",), pa_vars=("pa", "pa_bins"),
                     file_filter=r"svypad", notes="L2 survey PAD, differential energy flux"),
    "stereo_b": PadSpec("stereo_b", "IMPACT/SWEA", "2007-01", "behind/l2/impact/swea_pad",
                        flux_vars=("PAD_Data", "PAD"), energy_vars=("Energy", "ENERGY"),
                        pa_vars=("PitchAngle", "PITCH_ANGLE", "PA"), notes="L2 PAD"),
    "wind": PadSpec("wind", "3DP/EESA-L", "1995-01", "pad",
                    flux_vars=("FLUX",), energy_vars=("ENERGY",), pa_vars=("PANGLE",),
                    flux_axes=("energy", "pitch_angle"), notes="3DP elpd, electron number flux"),
}


def supported() -> list[str]:
    return sorted(SPECS)


# ---------------------------------------------------------------------------- paths
def root_dir(cadence) -> Path:
    """Root directory for a cadence: NATIVE_DIR for native data, REDUCED_DIR otherwise."""
    if storage.cadence_label(cadence) == "native":
        native = getattr(config, "NATIVE_DIR", None)
        if native:
            return Path(native)
    return Path(config.REDUCED_DIR)


def path(spacecraft: str, month: str, cadence=None) -> Path:
    return (root_dir(cadence) / spacecraft / storage.cadence_label(cadence) / "pad"
            / f"{spacecraft}_{month}.parquet")


def months(spacecraft: str, cadence=None) -> list[str]:
    d = root_dir(cadence) / spacecraft / storage.cadence_label(cadence) / "pad"
    return [f.stem[len(spacecraft) + 1:] for f in sorted(d.glob(f"{spacecraft}_*.parquet"))]


# ---------------------------------------------------------------------------- download
def _relocate(files, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for f in files or []:
        f = Path(f)
        if f.is_file() and f.parent != dest:
            shutil.move(str(f), dest / f.name)


def _download_maven(sc, spec: PadSpec, start, end) -> None:
    import requests
    from bs4 import BeautifulSoup

    from .spacecraft.maven import _download_file

    base = "https://spdf.gsfc.nasa.gov/pub/data/maven/swea/l2/svypad/"
    out_dir = sc.root / spec.raw_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(start, end - pd.Timedelta(days=1), freq="D")
    done = 0
    for (year, month), group in pd.Series(days, index=days).groupby([days.year, days.month]):
        log.info("maven PAD: looking for files of %d-%02d", year, month)
        url = f"{base}{year}/{month:02d}/"
        resp = requests.get(url, timeout=60)
        if resp.status_code != 200:
            log.warning("MAVEN SWEA directory listing failed (%s): %s", resp.status_code, url)
            continue
        latest: dict[str, str] = {}
        for a in BeautifulSoup(resp.content, "html.parser").find_all("a"):
            href = a.get("href") or ""
            m = re.search(r"_(\d{8})_", href)
            if href.endswith(".cdf") and "svypad" in href and m:
                latest[m.group(1)] = max(href, latest.get(m.group(1), ""))
        for day in group.index:
            done += 1
            key = day.strftime("%Y%m%d")
            dest = out_dir / latest.get(key, "")
            if key not in latest or (dest.exists() and dest.stat().st_size > 0):
                continue
            log.info("  [day %d/%d] downloading %s ...", done, len(days), latest[key])
            _download_file(url + latest[key], dest)


def _download_stereo(sc, spec: PadSpec, start, end, probe="ahead") -> None:
    """Download STEREO L2 SWEA PAD CDF files directly from SPDF."""
    import requests
    from urllib.parse import urljoin
    from bs4 import BeautifulSoup

    from .spacecraft._common import fetch

    base = f"https://spdf.gsfc.nasa.gov/pub/data/stereo/{probe}/l2/impact/swea/pad/"
    out_dir = sc.root / spec.raw_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for year in range(start.year, (end - pd.Timedelta(nanoseconds=1)).year + 1):
        url = f"{base}{year}/"
        log.info("%s PAD: looking for files of %d", sc.name, year)
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()

        for a in BeautifulSoup(resp.content, "html.parser").find_all("a"):
            href = a.get("href") or ""

            if not href.lower().endswith(".cdf"):
                continue

            # Extract YYYYMMDD from the filename.
            m = re.search(r"(?<!\d)(\d{8})(?!\d)", href)
            if not m:
                continue

            day = pd.to_datetime(m.group(1), format="%Y%m%d")
            if not (start.normalize() <= day < end.normalize()):
                continue

            todo.append((urljoin(url, href), out_dir / os.path.basename(href)))

    fetch(todo, f"{sc.name} PAD")


def download(sc, month) -> None:
    import pyspedas

    spec = SPECS[sc.name]
    start, end = parse_timeframe(month)
    tr = [fmt(start), fmt(end)]
    log.info("%s %s: downloading electron PAD", sc.name, month)
    if sc.name == "psp":
        pyspedas.projects.psp.spe(trange=tr, datatype="spe_sf0_pad", level="l3", get_support_data=True,
                                  downloadonly=True)
    elif sc.name == "solo":
        files = pyspedas.projects.solo.swa(trange=tr, level="l2", datatype="eas-padc",
                                           get_support_data=True, downloadonly=True)
        if not files:
            log.info("solo: no L2 eas-padc files, trying L1")
            files = pyspedas.projects.solo.swa(trange=tr, level="l1", datatype="eas-padc",
                                               get_support_data=True, downloadonly=True)
        # L2 files land inside swa/science/l2, which the plasma finder walks recursively -> move them.
        _relocate(files, sc.root / spec.raw_dir)
    elif sc.name == "stereo_a":
        _download_stereo(sc, spec, start, end)
    elif sc.name == "stereo_b":
        _download_stereo(sc, spec, start, end, probe="behind")
    elif sc.name == "wind":
        from .spacecraft._common import download_spdf

        download_spdf("wind/3dp/3dp_elpd", sc.root / spec.raw_dir, start, end)
    elif sc.name == "maven":
        _download_maven(sc, spec, start, end)
    log.info("%s %s: PAD download step finished", sc.name, month)


def find_raw(sc, month) -> list[str]:
    spec = SPECS[sc.name]
    start, end = parse_timeframe(month)
    files = sc._ff(sc.root / spec.raw_dir, fmt(start), fmt(end))
    if spec.file_filter:
        files = [f for f in files if re.search(spec.file_filter, os.path.basename(f))]
    return sorted(f for f in files if f.endswith(".cdf"))


# ---------------------------------------------------------------------------- read
def _lookup(names, candidates, patterns=(), exclude=r"delta|err|dpa|flag|quality|label|depend"):
    """Case-insensitive variable lookup: candidate names first, then name patterns."""
    low = {n.lower(): n for n in names}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    for n in names:
        if re.search(exclude, n, re.I):
            continue
        if any(re.search(p, n, re.I) for p in patterns):
            return n
    return None


def _per_time(arr, n_time, n_bins, what):
    """Energy / pitch-angle array -> (n_time, n_bins); static axes are broadcast."""
    a = np.asarray(arr, dtype=float)
    a = np.squeeze(a) if a.ndim > 1 and a.shape[0] != n_time else a
    if a.ndim == 1:
        if a.size != n_bins:
            raise ValueError(f"{what}: length {a.size} != {n_bins}")
        return np.tile(a, (n_time, 1))
    if a.shape[0] != n_time:
        raise ValueError(f"{what}: shape {a.shape} does not match {n_time} samples")
    ax = [i for i in range(1, a.ndim) if a.shape[i] == n_bins]
    if not ax:
        raise ValueError(f"{what}: no axis of length {n_bins} in {a.shape}")
    idx = [slice(None)] + [slice(None) if i == ax[0] else 0 for i in range(1, a.ndim)]
    return a[tuple(idx)]


def _read_solo_l1_pad(cdf, names):
    """Read SOLO EAS L1 burst-mode data and calculate pitch angles."""

    required = [
        "EPOCH",
        "SWA_EAS_BM_Data",
        "SWA_EAS_ENERGY",
        "SWA_EAS_ELEVATION",
        "SWA_EAS_AZIMUTH",
        "SWA_EAS_MagDataUsed",
        "EAS_TO_MAG",
    ]
    missing = [v for v in required if v not in names]
    if missing:
        raise KeyError(f"SOLO L1 PAD missing variables: {missing}")

    t = cu.to_datetime_index(
        cdf.varget("EPOCH"), "cdf_tt2000"
    )

    raw = np.asarray(cdf.varget("SWA_EAS_BM_Data"), dtype=float)
    energy = np.asarray(cdf.varget("SWA_EAS_ENERGY"), dtype=float)
    elevation = np.asarray(cdf.varget("SWA_EAS_ELEVATION"), dtype=float)
    azimuth = np.asarray(cdf.varget("SWA_EAS_AZIMUTH"), dtype=float)
    b_mag = np.asarray(cdf.varget("SWA_EAS_MagDataUsed"), dtype=float)
    rotation = np.asarray(cdf.varget("EAS_TO_MAG"), dtype=float)

    nt, n_elev, n_energy, n_az = raw.shape

    if len(t) != nt:
        raise ValueError("EAS data and EPOCH lengths differ")

    if energy.shape != (nt, n_energy):
        raise ValueError(f"Unexpected energy shape: {energy.shape}")

    if elevation.shape != (nt, n_elev):
        raise ValueError(f"Unexpected elevation shape: {elevation.shape}")

    if azimuth.shape != (n_az,):
        raise ValueError(f"Unexpected azimuth shape: {azimuth.shape}")

    # Mask CDF fill values.
    fill = cdf.varattsget("SWA_EAS_BM_Data").get("FILLVAL")
    if fill is not None:
        raw[raw == fill] = np.nan

    raw[raw < 0] = np.nan

    for a in (energy, elevation, azimuth, b_mag, rotation):
        a[a <= -1e30] = np.nan

    # Instrument look directions.
    # Assumes spherical coordinates:
    # x = cos(elevation)*cos(azimuth)
    # y = cos(elevation)*sin(azimuth)
    # z = sin(elevation)

    el = np.deg2rad(elevation[:, :, None])
    az = np.deg2rad(azimuth[None, None, :])

    ce = np.cos(el)

    look_eas = np.stack(
        np.broadcast_arrays(
            ce * np.cos(az),
            ce * np.sin(az),
            np.sin(el) * np.ones_like(az)
        ),
        axis=-1
    )

    # Transform EAS look directions into MAG coordinates.
    look_mag = np.einsum(
        "tij,tpaj->tpai",
        rotation,
        look_eas
    )

    # Normalize magnetic field and calculate pitch angle.
    b_norm = np.linalg.norm(b_mag, axis=1)

    b_unit = np.full_like(b_mag, np.nan)
    valid_b = np.isfinite(b_norm) & (b_norm > 0)

    b_unit[valid_b] = (
        b_mag[valid_b] / b_norm[valid_b, None]
    )

    dot = np.einsum("tpai,ti->tpa", look_mag, b_unit)
    pa = np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))

    # Reorder flux:
    # (time, elevation, energy, azimuth)
    # -> (time, elevation, azimuth, energy)
    # -> (time, pitch_angle_bin, energy)

    flux = raw.transpose(0, 1, 3, 2).reshape(
        nt, n_elev * n_az, n_energy
    )

    pa = pa.reshape(nt, n_elev * n_az)

    units = {
        "flux": str(cdf.varattsget("SWA_EAS_BM_Data").get("UNITS", "")),
        "energy": str(cdf.varattsget("SWA_EAS_ENERGY").get("UNITS", "")),
        "pitch_angle": "degree",
    }

    return dict(
        time=t,
        flux=flux.astype(np.float32),
        energy=energy,
        pitch_angle=pa,
        vars=dict(
            time="EPOCH",
            flux="SWA_EAS_BM_Data",
            energy="SWA_EAS_ENERGY",
            pitch_angle="calculated_from_EAS_TO_MAG",
        ),
        units=units,
    )


def _to_times(values, kind: str) -> pd.DatetimeIndex:
    """CDF_EPOCH / TT2000 variables, or plain numbers holding Unix seconds (Wind 3DP elpd)."""
    if kind in _TIME_TYPES:
        return cu.to_datetime_index(values, _TIME_TYPES[kind])
    sec = np.array(values, dtype=float).ravel()
    sec[~((sec > 0) & (sec < 1e10))] = np.nan                  # fill values -> NaT
    good = sec[np.isfinite(sec)]
    if good.size and np.median(good) < 5e8:                    # before 1985: not Unix seconds
        raise ValueError(f"unknown time format ({kind}), first values {good[:3]}")
    return pd.DatetimeIndex(pd.to_datetime(sec, unit="s")).as_unit("ns")


def read_file(spec: PadSpec, file: str) -> dict:
    """One CDF -> dict(time, flux[T, pa, E], energy[T, E], pitch_angle[T, pa], vars, units). Raises on bad files."""
    import cdflib

    cdf = cdflib.CDF(file)
    info = cdf.cdf_info()
    names = list(getattr(info, "zVariables", None) or info["zVariables"])
    if spec.spacecraft == "solo":
        return _read_solo_l1_pad(cdf, names)

    tvar = _lookup(names, spec.time_vars, (r"epoch", r"^time"))
    fvar = _lookup(names, spec.flux_vars, (r"pad", r"eflux", r"flux", r"_data$"))
    evar = _lookup(names, spec.energy_vars, (r"energy",))
    pvar = _lookup(names, spec.pa_vars, (r"pitch", r"(^|_)pa(_|$)"))
    missing = [k for k, v in dict(time=tvar, flux=fvar, energy=evar, pitch_angle=pvar).items() if v is None]
    if missing:
        raise KeyError(f"cannot identify {missing} among variables {names}")

    kind = str(cdf.varinq(tvar).Data_Type_Description)
    t = _to_times(cdf.varget(tvar), kind)
    flux = np.asarray(cdf.varget(fvar), dtype=float)
    if flux.ndim != 3 or flux.shape[0] != len(t):
        raise ValueError(f"{fvar}: expected (time, a, b) with {len(t)} samples, got {flux.shape}")

    fill = cdf.varattsget(fvar).get("FILLVAL")
    flux = cu.mask_fill(flux, also=[fill] if np.ndim(fill) == 0 and fill is not None and np.isfinite(fill) else ())
    flux[flux < 0] = np.nan

    n_a, n_b = flux.shape[1:]
    energy_raw, pa_raw = cdf.varget(evar), cdf.varget(pvar)
    # decide which flux axis is energy and which is pitch angle (file order can differ from spec)
    order = spec.flux_axes
    n_e = n_b if order[1] == "energy" else n_a
    n_p = n_a if order[1] == "energy" else n_b
    try:
        energy = _per_time(energy_raw, len(t), n_e, "energy")
        pa = _per_time(pa_raw, len(t), n_p, "pitch angle")
    except ValueError:                                   # try the swapped axis order
        order = order[::-1]
        n_e, n_p = n_p, n_e
        energy = _per_time(energy_raw, len(t), n_e, "energy")
        pa = _per_time(pa_raw, len(t), n_p, "pitch angle")
    if order[0] == "energy":                             # -> (time, pitch_angle, energy)
        flux = np.swapaxes(flux, 1, 2)
    for a in (energy, pa):
        a[a <= -1e30] = np.nan
    units = {}
    for key, var in (("flux", fvar), ("energy", evar), ("pitch_angle", pvar)):
        u = cdf.varattsget(var).get("UNITS", "")
        units[key] = str(u)
    return dict(time=t, flux=flux.astype(np.float32), energy=energy, pitch_angle=pa,
                vars=dict(time=tvar, flux=fvar, energy=evar, pitch_angle=pvar), units=units)



def read_month(sc, spec: PadSpec, files: list[str]):
    """All files of a month -> (DataFrame, meta). Unreadable or shape-inconsistent files are skipped and logged."""
    chunks, skipped, shape, used, units = [], [], None, None, {}
    for f in files:
        try:
            r = read_file(spec, f)
        except Exception as exc:
            log.warning("SKIPPING %s PAD file %s: %s", sc.name, f, exc)
            skipped.append(f)
            continue
        s = r["flux"].shape[1:]
        if shape is None:
            shape, used, units = s, r["vars"], r["units"]
        elif s != shape:
            log.warning("SKIPPING %s: shape %s differs from %s", f, s, shape)
            skipped.append(f)
            continue
        n = len(r["time"])
        chunks.append(pd.DataFrame({
            "flux": list(r["flux"].reshape(n, -1)),
            "energy": list(r["energy"].astype(np.float32)),
            "pitch_angle": list(r["pitch_angle"].astype(np.float32)),
        }, index=r["time"]))
    if not chunks:
        return pd.DataFrame(), {"skipped_files": skipped}
    df = pd.concat(chunks).sort_index()
    df = df[~df.index.duplicated(keep="first") & df.index.notna()]
    meta = {"n_pa": shape[0], "n_energy": shape[1], "source_variables": used, "units": units,
            "skipped_files": skipped}
    return df, meta


def _month_slice(df: pd.DataFrame, month: str) -> pd.DataFrame:
    start, end = parse_timeframe(month)
    return df[(df.index >= start) & (df.index < end)]


# ---------------------------------------------------------------------------- rebin
def _ns(index) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(index).values.astype("datetime64[ns]").astype(np.int64))


def rebin(df: pd.DataFrame, meta: dict, cadence, month: str) -> pd.DataFrame:
    """Native PAD -> regular grid, same bins as the plasma products ([t, t+cadence), labelled at the centre).

    flux, energy and pitch_angle are the NaN-aware mean of the native samples in each bin. Empty bins are
    kept (all NaN, n_samples = 0) so the time axis matches the plasma product of the same cadence.
    """
    n_pa, n_e = int(meta["n_pa"]), int(meta["n_energy"])
    start, end = parse_timeframe(month)
    centers = pd.DatetimeIndex(regular_grid(start, end, cadence).centers)
    step = int(pd.Timedelta(parse_cadence(cadence)).value)           # ns
    n = len(centers)

    times, flux, energy, pa = unpack(df, meta)
    flux = flux.reshape(len(times), -1)
    k = (_ns(times) - (_ns(centers)[0] - step // 2)) // step         # bin number per sample (times are sorted)
    bounds = np.searchsorted(k, np.arange(n + 1))

    out_f = np.full((n, n_pa * n_e), np.nan, np.float32)
    out_e = np.full((n, n_e), np.nan, np.float32)
    out_p = np.full((n, n_pa), np.nan, np.float32)
    counts = np.diff(bounds)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)               # all-NaN slices -> NaN
        for i in np.flatnonzero(counts):
            a, b = bounds[i], bounds[i + 1]
            out_f[i] = np.nanmean(flux[a:b], axis=0)
            out_e[i] = np.nanmean(energy[a:b], axis=0)
            out_p[i] = np.nanmean(pa[a:b], axis=0)
    out = pd.DataFrame({"flux": list(out_f), "energy": list(out_e), "pitch_angle": list(out_p),
                        "n_samples": counts.astype(np.int32)}, index=centers)
    out.index.name = "Time"
    return out


def rebin_meta(meta: dict, cadence) -> dict:
    return {**meta, "cadence": storage.cadence_label(cadence), "bin_label": "centre",
            "aggregation": "nanmean of native samples (flux, energy, pitch_angle); n_samples = native samples per bin",
            "derived_from": "native"}


# ---------------------------------------------------------------------------- load / unpack
def unpack(df: pd.DataFrame, meta: dict):
    """-> times, flux (T, n_pa, n_energy), energy (T, n_energy), pitch_angle (T, n_pa)"""
    n_pa, n_e = int(meta["n_pa"]), int(meta["n_energy"])
    flux = np.stack(df["flux"].to_numpy()).reshape(len(df), n_pa, n_e)
    return df.index, flux, np.stack(df["energy"].to_numpy()), np.stack(df["pitch_angle"].to_numpy())


def summary(df: pd.DataFrame, meta: dict):
    """-> times, mean pitch angle (n_pa,), flux averaged over energy (T, n_pa). For quick-look plots."""
    times, flux, _, pitch = unpack(df, meta)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return times, np.nanmean(pitch, axis=0), np.nanmean(flux, axis=2)


def load(spacecraft: str, month: str, cadence=None):
    """A cadence that was not saved is derived from the native product (like Spacecraft.load)."""
    if cadence == 'min':
        cadence = None
    p = path(spacecraft, month, cadence)
    if p.exists():
        return unpack(storage.read(p), storage.read_meta(p))
    native = path(spacecraft, month)
    if cadence is None or not native.exists():
        log.warning("no PAD data for %s %s", spacecraft, month)
        return None
    meta = storage.read_meta(native)
    return unpack(rebin(storage.read(native), meta, cadence, month), meta)


# ---------------------------------------------------------------------------- pipeline
def process_month(sc, month: str, cadences=(), overwrite=False, keep_raw=False, load=False):
    """Native PAD plus the requested cadences (rebinned from native, no raw files needed).

    Returns (status, products) with products = {cadence: (DataFrame, meta)}, native under the key None.
    It holds what was built in this call; with load=True the existing files of native and of every requested
    cadence are read as well (pipeline passes load=plot so that _plot can use them).
    """
    spec = SPECS[sc.name]
    if pd.Timestamp(month) < pd.Timestamp(max(sc.first_month, spec.first_month)):
        log.info("%s: no PAD data before %s, skipping %s", sc.name, spec.first_month, month)
        return "before_mission", {}
    target = path(sc.name, month)
    products, status = {}, "exists"
    if overwrite or not target.exists():
        download(sc, month)
        files = find_raw(sc, month)
        if not files:
            log.warning("%s %s: no PAD files found", sc.name, month)
            return "no_data", {}
        df, meta = read_month(sc, spec, files)
        skipped = meta["skipped_files"]
        df = _month_slice(df, month) if len(df) else df
        if df.empty:
            log.warning("%s %s: no valid PAD samples (%d file(s) skipped)", sc.name, month, len(skipped))
            return "no_data", {}

        meta.update(spacecraft=sc.name, instrument=spec.instrument, product="electron_pad", cadence="native",
                    dims=["time", "pitch_angle", "energy"], flux_layout="flux.reshape(n_pa, n_energy)",
                    notes=spec.notes, pipeline_version=config.PIPELINE_VERSION)
        storage.save(df, target, meta)
        products[None] = (df, meta)
        status = "ok"
        if storage.num_rows(target) != len(df):
            log.error("%s %s: written PAD file does not match the DataFrame, raw data kept", sc.name, month)
        elif skipped:
            log.warning("%s %s: %d PAD file(s) skipped, raw data kept", sc.name, month, len(skipped))
        elif not keep_raw:
            for f in files:                                  # only PAD files; plasma raw data is untouched
                try:
                    os.remove(f)
                except OSError as exc:
                    log.warning("could not delete %s: %s", f, exc)
    else:
        log.info("%s %s: PAD product exists, reusing", sc.name, month)

    cadences = [c for c in cadences if c is not None]
    for cad in cadences:
        cad_path = path(sc.name, month, cad)
        if overwrite or not cad_path.exists():
            if None not in products:
                products[None] = (storage.read(target), storage.read_meta(target))
            df, meta = products[None]
            meta_c = rebin_meta(meta, cad)
            products[cad] = (rebin(df, meta, cad, month), meta_c)
            storage.save(products[cad][0], cad_path, meta_c)
    if load:
        for cad in [None, *cadences]:
            p = path(sc.name, month, cad)
            if cad not in products and p.exists():
                products[cad] = (storage.read(p), storage.read_meta(p))
    return status, products


def run(sc, months, cadences=None, overwrite=False, keep_raw=False) -> dict:
    """Same month loop as pipeline.run: one bad month never aborts the batch.

    cadences: iterable of cadences to store besides native. None -> config.SAVE_CADENCES.
    """
    sc = pipeline._resolve(sc)
    if sc.name not in SPECS:
        raise KeyError(f"no electron PAD product for {sc.name!r}; supported: {supported()}")
    if isinstance(months, str):
        months = [months]
    if cadences is None:
        cadences = config.SAVE_CADENCES
    elif isinstance(cadences, str):
        cadences = [cadences]
    results = {}
    for m in months:
        try:
            results[m] = process_month(sc, m, cadences, overwrite, keep_raw)[0]
        except Exception as exc:
            log.exception("%s %s PAD failed", sc.name, m)
            pipeline._log_failure(sc, f"{m}:pad", exc)
            results[m] = f"FAILED: {exc!r}"
    return results


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Download and save electron PAD data")
    ap.add_argument("spacecraft", choices=supported() + ["all"])
    ap.add_argument("first_month")
    ap.add_argument("last_month", nargs="?")
    ap.add_argument("--cadences", nargs="*", default=None, help="besides native; default config.SAVE_CADENCES")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--keep-raw", action="store_true")
    a = ap.parse_args(argv)
    config.setup_logging()
    ms = pipeline.month_range(a.first_month, a.last_month or a.first_month)
    for name in supported() if a.spacecraft == "all" else [a.spacecraft]:
        print(name, run(name, ms, a.cadences, a.overwrite, a.keep_raw))