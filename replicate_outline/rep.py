"""
rep.py
======
Outline replicate: a second, independent outline of every valve of the final export,
made with the same steps 01 (SAM) and 02 (check window) of thelandmarkmaker_project.

Nothing of the original set is read for the outline or written over:
  * input crops, selection.csv and input_manifest.csv: the original set (read only),
  * everything else: output/<SET_NAME>/R_outline_replicate/ (own _main, own blind codes,
    own random order, own exclusions, own logs, own run_meta.json).

Only two things differ from the original run (both stored in run_meta.json):
  * SAM prompts: 35/50/65 % of the apex line, shifted 6 px sideways (-, +, -),
    instead of 30/50/70 % on the line, so SAM gets an independent start;
  * only the valves of the final export (IDs from 06_export_r/<SOURCE>/ALL/mean.tps).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import lm_config as C
import manifest as M
import outline as O

REP_FOLDER = 'R_outline_replicate'
PROMPT_FRACS = (0.35, 0.50, 0.65)    # original 01: (0.30, 0.50, 0.70)
PROMPT_PERP_PX = (-6.0, 6.0, -6.0)   # original 01: (0, 0, 0)


class RepPaths(C.Paths):
    """Paths of the replicate. Input = the original set; output = output/<SET>/R_outline_replicate/."""

    def __init__(self, root, set_name):
        super().__init__(root, set_name)
        self.set_name_original = self.set_name
        self.set_name = f'{set_name}|outline_replicate'      # own blind codes + own random order
        self.rep = self.out / REP_FOLDER
        self.out = self.rep
        self.main = self.rep / '_main'
        self.outline_auto = self.rep / '01_outline_auto'
        self.outline = self.rep / '02_outline'
        self.me = self.rep / '05_me_unused'
        self.export = self.rep / '06_export_unused'
        self.r_input = self.rep / 'R_input'
        self.run_meta = self.rep / 'run_meta.json'
        self.excluded = self.main / 'excluded.txt'
        self.exclusion_log = self.main / 'exclusion_log.csv'
        self.outline_log = self.main / 'outline_log.csv'
        self.fixator_log = self.main / 'fixator_log.csv'
        self.master = self.main / 'valves_master.csv'
        # the original export (read only)
        self.original_export = self.root / 'output' / self.set_name_original / '06_export_r'

    def __repr__(self):
        return f'RepPaths(set={self.set_name_original!r}, out={str(self.rep)!r})'


def ids_from_tps(path):
    ids = [ln.strip()[3:] for ln in Path(path).read_text().splitlines() if ln.strip().startswith('ID=')]
    if not ids:
        raise RuntimeError(f'no ID= lines in {path}')
    return set(ids)


def _prompt_points_rep(H, W, prior=None, fracs=PROMPT_FRACS):
    """Replicate prompts: along the apex line (or the vertical centre line) at PROMPT_FRACS,
    each shifted PROMPT_PERP_PX perpendicular to that line."""
    if prior is not None:
        (tx, ty), (bx, by) = prior
    else:
        tx, ty, bx, by = W / 2, 0.0, W / 2, float(H)
    d = np.array([bx - tx, by - ty], float)
    d /= (np.hypot(*d) or 1.0)
    nrm = np.array([-d[1], d[0]])
    pts = []
    for f, s in zip(fracs, PROMPT_PERP_PX):
        x, y = np.array([tx + f * (bx - tx), ty + f * (by - ty)]) + s * nrm
        pts.append([int(round(min(max(x, 0), W - 1))), int(round(min(max(y, 0), H - 1)))])
    return pts


def activate(paths, ids):
    """Use the replicate prompts and limit the input to the given valve IDs (this Python session only).
    Returns the IDs that have no crop in the input set (should be empty)."""
    O._prompt_points = _prompt_points_rep
    orig = getattr(M, '_list_images_original', M.list_images)
    M._list_images_original = orig

    def list_images(input_dir):
        return [p for p in orig(input_dir) if M.sid_of(p.parent.name, p.name) in ids]
    M.list_images = list_images
    have = {M.sid_of(p.parent.name, p.name) for p in orig(paths.input)}
    return sorted(set(ids) - have)


def settings():
    return {'prompt_fracs': list(PROMPT_FRACS), 'prompt_perp_px': list(PROMPT_PERP_PX),
            'original_prompt_fracs': [0.30, 0.50, 0.70], 'original_prompt_perp_px': [0, 0, 0]}
