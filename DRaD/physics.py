"""Plasma physics in ONE place. Inputs/outputs use the units in UNITS.

Every function is vectorised (scalars, numpy arrays, pandas Series).
All pressures come from scipy.constants so unit slips cannot hide in
hand-typed prefactors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import constants as _c

M_P = _c.m_p                  # kg
K_B = _c.k                    # J/K
MU_0 = _c.mu_0                # N/A^2
EV_IN_K = _c.e / _c.k         # 11604.518 K per eV
AU_KM = 149_597_870.7
OMEGA_SUN = 2 * np.pi / (25.38 * 86400.0)   # sidereal solar rotation, rad/s (~2.865e-6)

UNITS = {
    "R": "AU", "LAT": "deg", "INERT_LON": "deg", "CARR_LON": "deg", "CARR_LON_RAD": "rad",
    "B_R": "nT", "B_T": "nT", "B_N": "nT", "B": "nT (mean of |B|)", "B_rms": "nT (sqrt(mean(|B|^2)))",
    "V_R": "km/s", "V_T": "km/s", "V_N": "km/s", "V": "km/s",
    "N": "cm^-3", "T": "K (protons)",
    "P_ram": "nPa", "P_th": "nPa (protons only)", "P_B": "nPa", "P_tot": "nPa (P_th + P_B)",
    "Beta": "proton beta", "V_A": "km/s", "M_A": "Alfven Mach number",
    "S_P": "eV cm^2", "POL": "+1 outward / -1 inward (Parker projection)",
}

# Columns that add_derived() owns: always recomputed, never stored-then-trusted.
DERIVED = ["P_ram", "P_th", "P_B", "P_tot", "Beta", "V_A", "M_A", "S_P", "POL"]


def ram_pressure_nPa(N_cm3, V_kms):
    """m_p * N * V^2 (protons only)."""
    return M_P * (N_cm3 * 1e6) * (V_kms * 1e3) ** 2 * 1e9


def thermal_pressure_nPa(N_cm3, T_K):
    """N k_B T (protons only)."""
    return (N_cm3 * 1e6) * K_B * T_K * 1e9


def magnetic_pressure_nPa(B_nT):
    """B^2 / (2 mu_0). Pass sqrt(<B^2>) to get the *mean* magnetic pressure of a bin."""
    return (B_nT * 1e-9) ** 2 / (2 * MU_0) * 1e9


def alfven_speed_kms(B_nT, N_cm3):
    return (B_nT * 1e-9) / np.sqrt(MU_0 * M_P * N_cm3 * 1e6) / 1e3


def entropy_Sp(N_cm3, T_K):
    """S_p = T[eV] / N^(2/3), in eV cm^2."""
    return (T_K / EV_IN_K) / np.power(N_cm3, 2.0 / 3.0)


def polarity(B_R, B_T, r_au, v_kms, lat_deg=0.0):
    """Sign of B projected on the nominal outward Parker direction (RTN frame).

    Parker spiral: B_T / B_R = -Omega r cos(lat) / V, so the outward unit vector
    is proportional to (1, -a) with a = Omega r cos(lat) / V and
    polarity = sign(B_R - a B_T).   r must be in km for a to be dimensionless.
    NB: inside switchbacks this flips; use strahl pitch angles for real polarity.
    """
    r_km = np.asarray(r_au, dtype=float) * AU_KM
    v = np.where(np.asarray(v_kms, dtype=float) > 0, v_kms, np.nan)
    a = OMEGA_SUN * r_km * np.cos(np.deg2rad(lat_deg)) / v
    return np.sign(B_R - a * B_T)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with all derived columns (re)computed from base columns.

    Missing inputs simply mean the dependent columns are not created. Stale
    derived columns that come from an old file are dropped first.
    """
    out = df.drop(columns=[c for c in DERIVED if c in df.columns]).copy()
    with np.errstate(all="ignore"):
        N = out["N"].where(out["N"] > 0) if "N" in out else None
        T = out["T"].where(out["T"] > 0) if "T" in out else None
        V = out["V"].where(out["V"] > 0) if "V" in out else None
        Bm = out["B_rms"] if "B_rms" in out else out.get("B")

        if N is not None and V is not None:
            out["P_ram"] = ram_pressure_nPa(N, V)
        if N is not None and T is not None:
            out["P_th"] = thermal_pressure_nPa(N, T)
        if Bm is not None:
            out["P_B"] = magnetic_pressure_nPa(Bm)
        if "P_th" in out and "P_B" in out:
            out["P_tot"] = out["P_th"] + out["P_B"]
            out["Beta"] = out["P_th"] / out["P_B"].where(out["P_B"] > 0)
        if Bm is not None and N is not None:
            out["V_A"] = alfven_speed_kms(Bm, N)
            if V is not None:
                out["M_A"] = V / out["V_A"]
        if N is not None and T is not None:
            out["S_P"] = entropy_Sp(N, T)
        if all(c in out for c in ("B_R", "B_T", "R")) and V is not None:
            lat = out["LAT"] if "LAT" in out else 0.0
            out["POL"] = polarity(out["B_R"], out["B_T"], out["R"], V, lat)
    return out


def add_legacy_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Old column names so utils.plot_timeseries & co keep working.

    P_t  -> P_ram (it was always the ram pressure, mislabelled)
    P    -> P_ram + P_B (what the old code called 'P', now with correct constants)
    Note: 'Beta' now means proton beta, NOT the old 2*M_A^2.
    """
    out = df.copy()
    if "P_ram" in out:
        out["P_t"] = out["P_ram"]
        if "P_B" in out:
            out["P"] = out["P_ram"] + out["P_B"]
    return out
