"""STEREO-B: IMPACT/MAG and PLASTIC, same products and readers as STEREO-A. Data end in 2014-09."""
from __future__ import annotations

import logging

from .base import fmt, install_module_api, parse_timeframe
from .stereo_a import STEREOA

log = logging.getLogger(__name__)


class STEREOB(STEREOA):
    name = "stereo_b"
    horizons_id = "Behind"
    spacecraft_id = 5

    def download(self, timeframe):
        import pyspedas

        start, end = parse_timeframe(timeframe)
        tr = [fmt(start), fmt(end)]
        log.info("stereo_b: [1/2] downloading MAG ...")
        pyspedas.projects.stereo.mag(trange=tr, probe="b", time_clip=True, get_support_data=True,
                                     downloadonly=True)
        log.info("stereo_b: [2/2] downloading PLASTIC ...")
        pyspedas.projects.stereo.plastic(trange=tr, probe="b", time_clip=True, get_support_data=True,
                                         level="l2", datatype="1min", downloadonly=True)
        log.info("stereo_b: download finished")

    def find_raw(self, t0, t1):
        return {
            "mag": self._ff(self.root / "impact" / "level1" / "behind", t0, t1),
            "plasma": self._ff(self.root / "plastic" / "level2" / "Protons"
                               / "Derived_from_1D_Maxwellian" / "behind", t0, t1),
        }


install_module_api(STEREOB(), globals())
