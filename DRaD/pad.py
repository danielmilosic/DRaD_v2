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
    solo      SWA/EAS        computed from L2 eas1/eas2-nm3d-def (normal-mode 3D) + MAG rtn-normal (shared with solo.py) (not great)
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
from .spacecraft._common import to_times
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
    "solo": PadSpec("solo", "SWA/EAS", "2020-02", "nm3d",
                    notes="PAD from normal-mode 3D (EAS1 + EAS2), differential energy flux, MAG rtn-normal"),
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


def _download_solo(sc, spec: PadSpec, tr) -> None:
    """Normal-mode 3D of both EAS heads (moved away from the PAS folder) plus the MAG files solo.py uses.

    MAG stays in <root>/mag, so files that are already there are not downloaded again. Those are
    remembered, so that the PAD clean-up only deletes MAG files that it downloaded itself.
    """
    import pyspedas

    sc._pad_keep = set(_solo_mag_files(sc, *tr))
    for head in _SOLO_HEADS:
        files = pyspedas.projects.solo.swa(trange=tr, level="l2", datatype=f"eas{head}-nm3d-def",
                                           get_support_data=True, downloadonly=True)
        if not files:
            log.warning("solo: no L2 eas%d-nm3d-def files for %s", head, tr)
        _relocate(files, sc.root / spec.raw_dir / f"eas{head}")
    pyspedas.projects.solo.mag(trange=tr, level="l2", datatype="rtn-normal", downloadonly=True)
    if not _solo_mag_files(sc, *tr):
        log.warning("solo: no L2 MAG rtn-normal files for %s", tr)


def _solo_mag_files(sc, t0, t1) -> list[str]:
    """MAG L2 rtn-normal files (not the 1-minute or burst ones) in the folder solo.py downloads to."""
    return [f for f in sc._ff(sc.root / "mag", t0, t1)
            if re.search(r"mag-rtn-normal_\d{8}.*\.cdf$", os.path.basename(f), re.I)]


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
        _download_solo(sc, spec, tr)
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
    dirs = [sc.root / spec.raw_dir]
    if sc.name == "solo":      # one search per product, so that files of the same day do not collide
        dirs = [sc.root / spec.raw_dir / f"eas{h}" for h in _SOLO_HEADS]
    files = [f for d in dirs for f in sc._ff(d, fmt(start), fmt(end))]
    if sc.name == "solo":
        files += _solo_mag_files(sc, fmt(start), fmt(end))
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


# ---------------------------------------------------------------------------- solo (normal-mode 3D)
_SOLO_HEADS = (1, 2)
# fixed pitch-angle grid for SolO; 11.25 deg = azimuth bin width of EAS
_SOLO_PA_EDGES = np.linspace(0.0, 180.0, 17)
_SOLO_ACQ_NS = 1_000_000_000      # one 3D distribution takes 1 s, EPOCH is at its centre
_SOLO_CHUNK = 64                  # records read at once (one record is 16 x 64 x 32 doubles)


def _cdf_names(cdf):
    info = cdf.cdf_info()
    return list(getattr(info, "zVariables", None) or info["zVariables"])


def _read_solo_mag(file: str):
    """MAG L2 rtn-normal -> (time in ns, B_RTN[T, 3]), finite samples only."""
    import cdflib

    cdf = cdflib.CDF(file)
    epoch = np.atleast_1d(cdf.varget("EPOCH"))
    b = np.asarray(cdf.varget("B_RTN"), dtype=float).reshape(len(epoch), 3)
    good = (epoch > 0) & np.all(np.isfinite(b) & (np.abs(b) < 1e30), axis=1)
    return _ns(cu.to_datetime_index(epoch[good], "cdf_tt2000")), b[good]


def _mean_b(t_ns, mag_t, mag_b):
    """Unit vector of B averaged over each EAS acquisition; NaN where MAG has no sample."""
    order = np.argsort(mag_t)
    mag_t, mag_b = mag_t[order], mag_b[order]
    total = np.vstack([np.zeros(3), np.cumsum(mag_b, axis=0)])
    a = np.searchsorted(mag_t, t_ns - _SOLO_ACQ_NS // 2, side="left")
    z = np.searchsorted(mag_t, t_ns + _SOLO_ACQ_NS // 2, side="right")
    b = np.full((len(t_ns), 3), np.nan)
    np.divide(total[z] - total[a], (z - a)[:, None], out=b, where=(z > a)[:, None])
    norm = np.linalg.norm(b, axis=1, keepdims=True)
    return np.divide(b, norm, out=np.full_like(b, np.nan), where=norm > 0)


def _read_solo_head(file: str, head: int, mag_t, mag_b) -> dict:
    """One NM3D file of one head -> per-bin SUM and COUNT of pixels, so the two heads can be combined.

    Data are (time, elevation, energy, azimuth). AZIMUTH is an electron flow direction, ELEVATION a look
    direction (hence the minus sign on z). Both are in the sensor frame, and EAS<head>_TO_RTN (one matrix
    per record) takes them to RTN, the frame of B.
    """
    import cdflib

    cdf = cdflib.CDF(file)
    names = _cdf_names(cdf)
    data_var = f"SWA_EAS{head}_NM3D_DEF_Data"
    energy_var = f"SWA_EAS{head}_ENERGY"
    required = ["EPOCH", data_var, energy_var, "SWA_EAS_ELEVATION", "SWA_EAS_AZIMUTH", f"EAS{head}_TO_RTN"]
    missing = [v for v in required if v not in names]
    if missing:
        raise KeyError(f"missing variables: {missing}")

    def static(name):
        return np.squeeze(np.asarray(cdf.varget(name), dtype=float))

    energy, elevation = static(energy_var), static("SWA_EAS_ELEVATION")
    azimuth = static("SWA_EAS_AZIMUTH")

    el = np.deg2rad(elevation)[:, None]
    az = np.deg2rad(azimuth)[None, :]
    v = np.stack(np.broadcast_arrays(np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)),
                 axis=-1).reshape(-1, 3)                                  # (pixel, 3), sensor frame

    epoch = np.atleast_1d(cdf.varget("EPOCH"))
    good = epoch > 0
    if not good.any():
        raise ValueError("no record with a valid EPOCH")
    times = cu.to_datetime_index(epoch[good], "cdf_tt2000")
    b = _mean_b(_ns(times), mag_t, mag_b)
    records = np.flatnonzero(good)

    n_pa, n_e, n_pix = len(_SOLO_PA_EDGES) - 1, energy.size, len(v)
    total = np.zeros((len(times), n_pa, n_e), np.float64)
    count = np.zeros((len(times), n_pa, n_e), np.int32)
    for i in range(0, len(records), _SOLO_CHUNK):
        rec = records[i:i + _SOLO_CHUNK]
        raw = np.asarray(cdf.varget(data_var, startrec=int(rec[0]), endrec=int(rec[-1])), dtype=float)
        raw = raw.reshape(-1, elevation.size, n_e, azimuth.size)[rec - rec[0]]
        pixels = raw.transpose(0, 1, 3, 2).reshape(len(rec), n_pix, n_e)
        finite = np.isfinite(pixels) & (pixels >= 0)                     # drops the -1e31 fill
        pixels = np.where(finite, pixels, 0.0)

        rotation = np.asarray(cdf.varget(f"EAS{head}_TO_RTN", startrec=int(rec[0]), endrec=int(rec[-1])),
                              dtype=float).reshape(-1, 3, 3)[rec - rec[0]]
        rotation[np.abs(rotation) > 1e30] = np.nan
        b_sensor = np.einsum("ti,tij->tj", b[i:i + len(rec)], rotation)   # B in the sensor frame
        cos_pa = b_sensor @ v.T                                          # (time, pixel)
        pa = np.rad2deg(np.arccos(np.clip(cos_pa, -1.0, 1.0)))
        which = np.clip(np.searchsorted(_SOLO_PA_EDGES, pa, side="right") - 1, 0, n_pa - 1)
        which[~np.isfinite(pa)] = -1                                     # no B: in no bin
        member = (which[:, None, :] == np.arange(n_pa)[None, :, None]).astype(float)   # (time, pa, pixel)
        total[i:i + len(rec)] = member @ pixels
        count[i:i + len(rec)] = np.rint(member @ finite.astype(float))

    units = str(cdf.varattsget(data_var).get("UNITS", ""))
    e_units = str(cdf.varattsget(energy_var).get("UNITS", ""))
    return dict(time=times, total=total, count=count, energy=energy, units=units, energy_units=e_units)


def _merge_heads(parts: list[dict]):
    """Combine the heads of one day. Samples seen by only one head are kept."""
    base = parts[0]
    t, total, count = base["time"], base["total"], base["count"]
    keep = ~t.duplicated()
    t, total, count = t[keep], total[keep], count[keep]
    for other in parts[1:]:
        if not np.allclose(base["energy"], other["energy"], rtol=0.05):
            raise ValueError("EAS1 and EAS2 energy tables differ by more than 5%")
        keep = ~other["time"].duplicated()
        ot, os_, oc = other["time"][keep], other["total"][keep], other["count"][keep]
        order = np.argsort(_ns(t))
        t, total, count = t[order], total[order], count[order]
        match = t.get_indexer(ot, method="nearest", tolerance=pd.Timedelta("1s"))
        hit = match >= 0
        np.add.at(total, match[hit], os_[hit])
        np.add.at(count, match[hit], oc[hit])
        t = t.append(ot[~hit])
        total = np.concatenate([total, os_[~hit]])
        count = np.concatenate([count, oc[~hit]])
    flux = np.full(total.shape, np.nan, np.float32)
    np.divide(total, count, out=flux, where=count > 0, casting="unsafe")
    energy = np.mean([p["energy"] for p in parts], axis=0)
    return t, flux, energy


def _read_month_solo(files: list[str]):
    """All NM3D + MAG files of a month -> (DataFrame, meta), processed day by day."""
    latest = {}                                            # (product folder, day) -> newest version
    for f in sorted(files, key=os.path.basename):
        m = re.search(r"_(\d{8})", os.path.basename(f))
        if m:
            product = "mag" if "mag-rtn" in os.path.basename(f).lower() else Path(f).parent.name
            latest[(product, m.group(1))] = f
    days = sorted({day for product, day in latest if product != "mag"})

    chunks, skipped, units = [], [], {}
    n_pa = len(_SOLO_PA_EDGES) - 1
    centres = (0.5 * (_SOLO_PA_EDGES[:-1] + _SOLO_PA_EDGES[1:])).astype(np.float32)
    n_e = None
    for day in days:
        eas = [(h, latest[(f"eas{h}", day)]) for h in _SOLO_HEADS if (f"eas{h}", day) in latest]
        try:
            if ("mag", day) not in latest:
                raise FileNotFoundError("no MAG file for this day")
            mag_t, mag_b = _read_solo_mag(latest[("mag", day)])
        except Exception as exc:
            log.warning("SKIPPING solo PAD day %s: %s", day, exc)
            skipped += [f for _, f in eas]
            continue
        parts = []
        for head, f in eas:
            try:
                parts.append(_read_solo_head(f, head, mag_t, mag_b))
            except Exception as exc:
                log.warning("SKIPPING solo PAD file %s: %s", f, exc)
                skipped.append(f)
        if not parts:
            continue
        try:
            t, flux, energy = _merge_heads(parts)
            if n_e not in (None, energy.size):
                raise ValueError(f"{energy.size} energies, expected {n_e}")
        except Exception as exc:
            log.warning("SKIPPING solo PAD day %s: %s", day, exc)
            skipped += [f for _, f in eas]
            continue
        n_e, n = energy.size, len(t)
        valid = np.isfinite(flux).any(axis=(1, 2))          # drop samples without B or data
        if not valid.all():
            log.info("solo %s: %d of %d samples have no MAG or no data", day, n - valid.sum(), n)
        units = {"flux": parts[0]["units"], "energy": parts[0]["energy_units"], "pitch_angle": "degree"}
        chunks.append(pd.DataFrame({
            "flux": list(flux[valid].reshape(valid.sum(), -1)),
            "energy": list(np.tile(energy.astype(np.float32), (valid.sum(), 1))),
            "pitch_angle": list(np.tile(centres, (valid.sum(), 1))),
        }, index=t[valid]))
    chunks = [c for c in chunks if len(c)]
    if not chunks:
        return pd.DataFrame(), {"skipped_files": skipped}
    df = pd.concat(chunks).sort_index()
    df = df[~df.index.duplicated(keep="first") & df.index.notna()]
    meta = {"n_pa": n_pa, "n_energy": n_e, "units": units, "skipped_files": skipped,
            "source_variables": {"flux": "SWA_EAS{1,2}_NM3D_DEF_Data", "energy": "SWA_EAS{1,2}_ENERGY",
                                 "pitch_angle": "calculated from B_RTN and EAS{1,2}_TO_RTN"}}
    return df, meta


def read_file(spec: PadSpec, file: str) -> dict:
    """One CDF -> dict(time, flux[T, pa, E], energy[T, E], pitch_angle[T, pa], vars, units). Raises on bad files."""
    import cdflib

    cdf = cdflib.CDF(file)
    names = _cdf_names(cdf)

    tvar = _lookup(names, spec.time_vars, (r"epoch", r"^time"))
    fvar = _lookup(names, spec.flux_vars, (r"pad", r"eflux", r"flux", r"_data$"))
    evar = _lookup(names, spec.energy_vars, (r"energy",))
    pvar = _lookup(names, spec.pa_vars, (r"pitch", r"(^|_)pa(_|$)"))
    missing = [k for k, v in dict(time=tvar, flux=fvar, energy=evar, pitch_angle=pvar).items() if v is None]
    if missing:
        raise KeyError(f"cannot identify {missing} among variables {names}")

    kind = str(cdf.varinq(tvar).Data_Type_Description)
    t = to_times(cdf.varget(tvar), kind)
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
    if spec.spacecraft == "solo":          # two sensor heads plus MAG, so not one file at a time
        return _read_month_solo(files)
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
                if f in getattr(sc, "_pad_keep", ()):        # solo MAG that was there before
                    continue
                try:
                    os.remove(f)
                except OSError as exc:
                    log.warning("could not delete %s: %s", f, exc)
    else:
        log.info("%s %s: PAD product exists, reusing", sc.name, month)

    cadences = [c for c in cadences if c is not None]
    for cad in cadences:
        if cad == 'min':
            cad = None
        if cad is None:
            continue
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
            if cad == 'min':
                cad = None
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