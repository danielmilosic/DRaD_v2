"""Spacecraft coordinates.

Fetch a coarse ephemeris ONCE per month (a single Horizons request instead of
hundreds), unwrap the angles, spline them onto any target grid and wrap again.
This works for native-cadence grids too (no per-timestamp Horizons/Carrington
calls) and has no day-boundary or +-175 degree wrap hacks.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

log = logging.getLogger(__name__)

COLS = ("R", "LAT", "INERT_LON", "CARR_LON")
ANGLES = ("INERT_LON", "CARR_LON")


def _seconds(index, ref) -> np.ndarray:
    return np.asarray((pd.DatetimeIndex(index) - ref) / pd.Timedelta(seconds=1), dtype=float)


def interpolate(table: pd.DataFrame, index, kind: str = "cubic") -> pd.DataFrame:
    """Interpolate a coordinate table (columns COLS, angles in deg, may wrap) onto `index`."""
    index = pd.DatetimeIndex(index)
    table = table[list(COLS)].dropna()
    table = table[~table.index.duplicated(keep="first")].sort_index()
    out = pd.DataFrame(index=index)
    if len(table) < 2:
        for c in COLS:
            out[c] = np.nan
        out["CARR_LON_RAD"] = np.nan
        return out
    ref = table.index[0]
    t, tq = _seconds(table.index, ref), _seconds(index, ref)
    for col in COLS:
        y = table[col].to_numpy(float)
        if col in ANGLES:
            y = np.rad2deg(np.unwrap(np.deg2rad(y)))
        vals = CubicSpline(t, y)(tq) if (kind == "cubic" and len(t) >= 4) else np.interp(tq, t, y)
        out[col] = vals % 360.0 if col in ANGLES else vals
    out["CARR_LON_RAD"] = np.deg2rad(out["CARR_LON"])
    return out


def _fetch_table(horizons_id: str, t0: pd.Timestamp, t1: pd.Timestamp, step: pd.Timedelta) -> pd.DataFrame:
    from DRaD import get_coordinates

    minutes = max(1, int(round(step / pd.Timedelta(minutes=1))))
    try:
        # one vectorised Horizons request for the whole window
        import astropy.units as u
        from sunpy.coordinates import get_horizons_coord

        fmt = "%Y-%m-%d %H:%M"
        coord = get_horizons_coord(
            horizons_id, {"start": t0.strftime(fmt), "stop": t1.strftime(fmt), "step": f"{minutes}m"}
        )
        times = pd.DatetimeIndex(coord.obstime.utc.to_datetime())
        r = coord.radius.to_value(u.AU)
        lat = coord.lat.to_value(u.deg)
        hci = coord.heliocentricinertial.lon.to_value(u.deg) % 360.0
    except Exception as exc:  # slow, per-timestamp fallback through the old helper
        log.warning("vectorised Horizons query failed (%s); falling back to per-timestamp queries at 2h", exc)
        times = pd.date_range(t0, t1, freq="2h")
        _, r, lat, hci = get_coordinates.get_coordinates(pd.DataFrame(index=times), horizons_id)
        r, lat, hci = np.asarray(r, float), np.asarray(lat, float), np.asarray(hci, float) % 360.0

    carr = get_coordinates.calculate_carrington_longitude_from_lon(times, hci)
    return pd.DataFrame({"R": r, "LAT": lat, "INERT_LON": hci, "CARR_LON": np.asarray(carr, float)}, index=times)


def spacecraft_coordinates(horizons_id: str, index, step: str = "10min") -> pd.DataFrame:
    """R [AU], LAT [deg], INERT_LON [deg], CARR_LON [deg], CARR_LON_RAD at every time in `index`."""
    index = pd.DatetimeIndex(index)
    step_td = pd.Timedelta(step)
    step_s = f"{int(step_td.total_seconds())}s"
    pad = 3 * step_td
    t0 = index.min().floor(step_s) - pad
    t1 = index.max().ceil(step_s) + pad
    table = _fetch_table(horizons_id, t0, t1, step_td)
    return interpolate(table, index)
