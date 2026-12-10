"""
tpsrelw_sliders.py
==================
Sliders file for tpsRelw, made from the same definition as sliders.csv for R
(scheme.sliders68: the 60 outline semilandmarks slide, the 2 apices and the
6 internal points are fixed).

Format: NTSYS matrix as written by tpsUtil ("Make sliders"):
    "comment line
    1 <rows> 3 0
    <before> <slide> <after>        (1-based landmark numbers, CW order)
Point <slide> slides along the line between <before> and <after>.

Use: tpsRelw -> Data: cw.tps / ccw_as_cw.tps / mean.tps -> Sliders: sliders_tpsrelw.nts.
The export (06) writes it into every folder (ALL and each locality).
"""
from __future__ import annotations

from pathlib import Path

import scheme as S
from lm_config import N_PER_SIDE


def sliders_nts_text(n=N_PER_SIDE):
    rows = S.sliders68(n)
    lines = [f'"sliders thelandmarkmaker_project, 68 points CW order, {len(rows)} semilandmarks',
             f'1 {len(rows)} 3 0']
    lines += [f'{a} {b} {c}' for a, b, c in rows]
    return '\n'.join(lines) + '\n'


def write_sliders_nts(export_dir, n=N_PER_SIDE, name='sliders_tpsrelw.nts'):
    """Write the tpsRelw sliders file into an export folder (e.g. 06_export_r/gross_only)."""
    f = Path(export_dir) / name
    f.write_text(sliders_nts_text(n))
    rows = S.sliders68(n)
    print(f'{f}: {len(rows)} sliders (first {rows[0]}, last {rows[-1]})')
    return f
