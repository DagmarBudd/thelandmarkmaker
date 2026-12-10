"""
lm_config.py
============
Paths and fixed settings of thelandmarkmaker_project.

One project, many input SETS. A set is one folder of verified crops copied from
the crop project (e.g. crops/verified_expert/ or crops/verified_random_seed2026_n20/)
together with its selection.csv. Every set has its own output folder, so two sets
never mix:

    thelandmarkmaker_project/
        code/                    this module and the other helpers
        notebooks/               00-06 + MAIN
        models/                  SAM checkpoint
        input/<SET_NAME>/        <locality>/<crop>.png + selection.csv + input_manifest.csv
        output/<SET_NAME>/       run_meta.json, _main/, 01_outline_auto/, 02_outline/,
                                 03_internal_cw|ccw/, 04_verified_cw|ccw/, 05_me/, 06_export_r/

Use in a notebook:
    import lm_config as C
    P = C.Paths(C.DEFAULT_ROOT, SET_NAME)
    P.outline_auto, P.internal('CW'), ...
"""
from __future__ import annotations

import hashlib
from pathlib import Path

DEFAULT_ROOT = '/content/drive/MyDrive/thelandmarkmaker_project'

N_PER_SIDE = 30                 # semilandmarks per side of the outline
N_OUTLINE = 2 * N_PER_SIDE + 2  # 62 = 2 apices + 2 x 30
N_INTERNAL = 6                  # HP, raphe_top, raphe_bot, DP, DL, HL (CW order)
N_TOTAL = N_INTERNAL + N_OUTLINE  # 68
SCHEME_VERSION = '68pt_internal_first_v1'   # same scheme as phase 1
IMG_EXT = ('.png', '.tif', '.tiff', '.jpg', '.jpeg')
ORIENTS = ('CW', 'CCW')


class Paths:
    """All folders of one input set. Nothing is created here except on request."""

    def __init__(self, root=DEFAULT_ROOT, set_name=None):
        if not set_name:
            raise ValueError('SET_NAME is empty - name the input set, e.g. "expert_2026-11".')
        self.root = Path(root)
        self.set_name = str(set_name)
        self.code = self.root / 'code'
        self.models = self.root / 'models'
        self.input = self.root / 'input' / self.set_name
        self.out = self.root / 'output' / self.set_name
        self.main = self.out / '_main'
        self.outline_auto = self.out / '01_outline_auto'
        self.outline = self.out / '02_outline'
        self.me = self.out / '05_me'
        self.export = self.out / '06_export_r'
        self.selection = self.input / 'selection.csv'
        self.input_manifest = self.input / 'input_manifest.csv'
        self.run_meta = self.out / 'run_meta.json'
        self.excluded = self.main / 'excluded.txt'
        self.exclusion_log = self.main / 'exclusion_log.csv'
        self.outline_log = self.main / 'outline_log.csv'
        self.fixator_log = self.main / 'fixator_log.csv'
        self.master = self.main / 'valves_master.csv'

    def internal(self, orient):
        return self.out / f'03_internal_{_o(orient).lower()}'

    def verified(self, orient):
        return self.out / f'04_verified_{_o(orient).lower()}'

    def make(self):
        for d in (self.out, self.main):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def __repr__(self):
        return f'Paths(set={self.set_name!r}, root={str(self.root)!r})'


def _o(orient):
    o = str(orient).upper()
    if o not in ORIENTS:
        raise ValueError(f'orient must be CW or CCW, not {orient!r}')
    return o


def list_sets(root=DEFAULT_ROOT):
    d = Path(root) / 'input'
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def code_version(code_dir):
    """Short hash of all .py files in code/ -> written to run_meta.json, so every
    output can be traced to the exact helper code that made it."""
    h = hashlib.sha1()
    for f in sorted(Path(code_dir).glob('*.py')):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def info():
    return (f'thelandmarkmaker_project | scheme {SCHEME_VERSION}: {N_INTERNAL} internal + '
            f'{N_OUTLINE} outline = {N_TOTAL} points | {N_PER_SIDE} semilandmarks per side')
