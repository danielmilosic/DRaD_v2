"""ONE download -> reduce -> save -> derive cadences -> plot -> clean-up loop for all spacecraft."""
from __future__ import annotations

import csv
import logging
from datetime import datetime

import pandas as pd

from . import config, physics, storage

log = logging.getLogger(__name__)


def legacy_cadences(cadence):
    """Old call style run(month, cadence): native is always written, plus the requested cadence."""
    return [cadence] if cadence else []


def month_range(first: str, last: str) -> list[str]:
    return [str(p) for p in pd.period_range(first, last, freq="M")]


def _resolve(sc):
    if isinstance(sc, str):
        from . import spacecraft

        return spacecraft.get(sc)
    return sc


def _log_failure(sc, month, exc) -> None:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.LOG_DIR / "failures.csv", "a", newline="") as fh:
        csv.writer(fh).writerow([datetime.now().isoformat(timespec="seconds"), sc.name, month, repr(exc)])


def plot_timeseries_pad(df, pad=None):
    """Static version of Spacecraft.visualize: V, N, T, |B| by polarity, B_RTN, S_p (with O7/O6 if available),
    (optional) electron PAD and spacecraft position R / LAT (if available).

    df  : legacy-aliased product (needs V N T B POL B_R B_T B_N S_P; uses O7_O6_RATIO, R, LAT if present)
    pad : (times, pitch_angle, flux[T, n_pa]) from pad.summary(), or None -> no PAD panel
    """
    import matplotlib.pyplot as plt
    import numpy as np

    pos_cols = [c for c in ('R', 'LAT') if c in df.columns]
    n = 6 + (pad is not None) + bool(pos_cols)
    fig, ax = plt.subplots(n, 1, sharex=True, figsize=(12, 1.9 * n), gridspec_kw=dict(hspace=0.06))
    x = df.index
    for a, (col, ylabel) in zip(ax, [('V', 'V [km/s]'), ('N', 'N [cm⁻³]'), ('T', 'T [K]')]):
        a.plot(x, df[col], color='black', lw=1, rasterized=True)
        a.set_ylabel(ylabel)

    positive = (df['POL'] > 0).to_numpy()
    for mask, color, name in [(positive, '#d62728', 'B (+)'), (~positive, '#1f77b4', 'B (−)')]:
        ax[3].plot(x[mask], df['B'][mask], '.', ms=2, color=color, label=name, rasterized=True)
    ax[3].set_ylabel('B [nT]')
    ax[3].legend(loc='upper right', ncol=2, markerscale=4, framealpha=0.75)

    for col, color in [('B_R', 'red'), ('B_T', 'green'), ('B_N', 'blue')]:
        ax[4].plot(x, df[col], color=color, lw=1, label=col, rasterized=True)
    ax[4].set_ylabel('B [nT]')
    ax[4].legend(loc='upper right', ncol=3, framealpha=0.75)

    # S_p (left axis), O7/O6 (right axis)
    ax[5].plot(x, df['S_P'], color='black', lw=1, rasterized=True)
    ax[5].axhspan(2.69, 4, color='grey', alpha=0.5, lw=0)
    ax[5].set_ylabel('S_p [eV cm²]')
    ax[5].set_yscale('log')
    if 'O7_O6_RATIO' in df.columns:
        twin = ax[5].twinx()
        twin.plot(x, df['O7_O6_RATIO'], color='darkorange', lw=1, rasterized=True)
        twin.set_yscale('log')
        twin.set_ylabel('O7/O6', color='darkorange')
        twin.tick_params(axis='y', which='both', colors='darkorange')

    if pad is not None:
        pt, pa, z = pad
        with np.errstate(divide='ignore', invalid='ignore'):
            logz = np.where(z > 0, np.log10(z), np.nan)
        finite = logz[np.isfinite(logz)]
        if finite.size:                                      # skip if there is no valid data
            lo, hi = np.percentile(finite, [0.5, 99.5])      # outlier limits
            logz = np.where((logz >= lo) & (logz <= hi), logz, np.nan)
        mesh = ax[6].pcolormesh(pt.values, pa, logz.T, shading='auto', cmap='viridis', rasterized=True)
        ax[6].set_ylim(0, 180)
        ax[6].set_ylabel('PA [deg]')
        cax = ax[6].inset_axes([1.01, 0, 0.012, 1])          # inset keeps the time axes aligned
        fig.colorbar(mesh, cax=cax, label='log10 flux')

    # spacecraft position at the bottom: R (left axis), LAT (right axis)
    if pos_cols:
        styles = {'R': ('R [au]', 'black'), 'LAT': ('LAT [deg]', 'purple')}
        axes = [ax[-1]] + ([ax[-1].twinx()] if len(pos_cols) == 2 else [])
        for a, col in zip(axes, pos_cols):
            label, color = styles[col]
            a.plot(x, df[col], color=color, lw=1, rasterized=True)
            a.set_ylabel(label, color=color)
            a.tick_params(axis='y', colors=color)

    ax[0].set_xlim(x[0], x[-1])
    fig.subplots_adjust(left=0.07, right=0.92, top=0.98, bottom=0.05)
    return fig


def _plot(sc, month, products: dict, native, pads: dict | None = None):
    # pads: {cadence: (DataFrame, meta)} electron PAD products (native under None), empty/None if the
    # spacecraft has no PAD. Arrays via pad.unpack(df, meta); the PLOT_CADENCE one is drawn as the last panel.
    import matplotlib.pyplot as plt

    cad = config.PLOT_CADENCE
    #cad = None
    df = products.get(cad)
    if df is None:
        p = storage.path(sc.name, month, cad)
        df = storage.read(p) if p.exists() else sc.rebin(native, cad, month)
    try:
        pad_data = None
        if pads:
            from . import pad as pad_mod
            if cad in pads:
                pad_data = pad_mod.summary(*pads[cad])
            elif None in pads:                           # PLOT_CADENCE not saved: derive it from native
                nat, meta = pads[None]
                pad_data = pad_mod.summary(pad_mod.rebin(nat, meta, cad, month), meta)
        fig = plot_timeseries_pad(physics.add_legacy_aliases(df), pad_data)
        out = config.PLOT_DIR / sc.name / f"{sc.name}_{month}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=100)
    except Exception:
        log.exception("plotting failed for %s %s", sc.name, month)
    finally:
        plt.close("all")


def process_month(sc, month: str, cadences, overwrite=False, keep_raw=False, plot=True, pad=True) -> str:
    if pd.Timestamp(month) < pd.Timestamp(sc.first_month):
        log.info("%s: no data before %s, skipping %s", sc.name, sc.first_month, month)
        return "before_mission"

    native_path = storage.path(sc.name, month, None)
    delete_raw = False                  # done after the PAD step, which may need the same files (solo MAG)
    if overwrite or not native_path.exists():
        sc.download(month)
        native = sc.reduce(month, None)
        storage.save(native, native_path, sc.metadata(None))
        verified = storage.num_rows(native_path) == len(native)
        if not verified:
            log.error("%s %s: written file does not match the DataFrame, raw data kept", sc.name, month)
        elif sc.skipped:
            log.warning("%s %s: %d file(s) skipped, raw data kept", sc.name, month, len(sc.skipped))
        elif not keep_raw:
            delete_raw = True
    else:
        log.info("%s %s: native product exists, reusing", sc.name, month)
        native = storage.read(native_path)

    products = {None: native}
    for cad in cadences:
        if cad == 'min':
            cad = None
        if cad is None:
            continue
        target = storage.path(sc.name, month, cad)
        if overwrite or not target.exists(): #SOMETHING WRONG HERE
            products[cad] = sc.rebin(native, cad, month) #SOMETHING WRONG HERE
            storage.save(products[cad], target, sc.metadata(cad))

    pads = {}
    if sc.name == 'solo': # SOLO PAD most likely not worth it
        pad = False
    if pad:
        from . import pad as pad_mod
        if sc.name in pad_mod.SPECS:
            try:
                _, pads = pad_mod.process_month(sc, month, cadences, overwrite, keep_raw, load=plot)
            except Exception:
                log.exception("%s %s PAD failed", sc.name, month)

    if delete_raw:
        sc.delete_raw(month)

    if plot:
        _plot(sc, month, products, native, pads)
    return "ok"


def run(sc, months, cadences=None, overwrite=False, keep_raw=False, plot=True, pad=True) -> dict:
    """Process one or many months. One bad month never aborts the batch.

    cadences: iterable of cadences to store besides native, e.g. ['6min', '1h'].
              None -> config.SAVE_CADENCES.
    """
    sc = _resolve(sc)
    if isinstance(months, str):
        months = [months]
    if cadences is None:
        cadences = config.SAVE_CADENCES
    elif isinstance(cadences, str):
        cadences = [cadences]
    results = {}
    for m in months:
        try:
            results[m] = process_month(sc, m, cadences, overwrite, keep_raw, plot, pad)
        except Exception as exc:
            log.exception("%s %s failed", sc.name, m)
            _log_failure(sc, m, exc)
            results[m] = f"FAILED: {exc!r}"
    return results