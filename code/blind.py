"""
blind.py
========
Random order and blinding of the three windows (02 outline, 03 internal, 04 Fixator).

Why: locality is the main factor of the thesis. Clicking locality by locality mixes
fatigue, learning and drift of the clicking style with the locality, and seeing
the locality name can bias the clicks. With BLIND = True
  * every window shows the valves in a random order, fixed by a seed derived from
    SET_NAME and the stage (02, 03 CW, 03 CCW and 04 each have their own order),
  * the window shows only a code (e.g. V137) instead of the locality and file name;
    the locality filter and the 'deformed' mark are hidden.

Nothing changes on disk: results are still saved as <locality>/<crop name>.tps with
ID=<locality>__<crop name>. The code table _main/blind_codes.csv (code, id, locality,
name) is made once (notebook 00) and never changed, so V137 is the same valve in
every window and every session.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

import manifest as M

CODES_COLS = ['code', 'id', 'locality', 'name']
STAGES = ('02_outline', '03_internal_CW', '03_internal_CCW', '04_fixator')


def seed_for(set_name, stage):
    """Deterministic 32-bit seed from the set name and the stage."""
    return int(hashlib.sha1(f'{set_name}|{stage}'.encode()).hexdigest()[:8], 16)


def codes_file(paths):
    return Path(paths.main) / 'blind_codes.csv'


def make_codes(paths):
    """Create _main/blind_codes.csv from the frozen input set (once). Returns {id: code}.
    An existing table is never rewritten; ids missing in it raise an error."""
    f = codes_file(paths)
    man = M.read_csv(paths.input_manifest)
    if not man:
        raise RuntimeError('input_manifest.csv is missing - run notebook 00 first.')
    ids = sorted({r['sid'] for r in man})
    if f.exists():
        have = {r['id']: r['code'] for r in M.read_csv(f)}
        missing = [i for i in ids if i not in have]
        if missing:
            raise RuntimeError(f'{f} lacks {len(missing)} valves of the input set (e.g. {missing[:3]}). '
                               'The set must not change after notebook 00.')
        return have
    rng = np.random.default_rng(seed_for(paths.set_name, 'codes'))
    perm = rng.permutation(len(ids))
    width = max(3, len(str(len(ids))))
    by_id = {r['sid']: r for r in man}
    rows = []
    for k, j in enumerate(perm, 1):
        sid = ids[j]
        rows.append({'code': f'V{k:0{width}d}', 'id': sid, 'locality': by_id[sid]['locality'],
                     'name': by_id[sid]['name']})
    M.write_csv(f, sorted(rows, key=lambda r: r['code']), CODES_COLS)
    return {r['id']: r['code'] for r in rows}


def codes(paths):
    """{id: code}; creates the table when it does not exist yet."""
    f = codes_file(paths)
    if f.exists():
        return {r['id']: r['code'] for r in M.read_csv(f)}
    return make_codes(paths)


def order(ids, set_name, stage):
    """The ids in the random order of one stage (same input -> same order)."""
    ids = sorted(set(ids))
    rng = np.random.default_rng(seed_for(set_name, stage))
    return [ids[j] for j in rng.permutation(len(ids))]


def sort_rows(rows, paths, stage, blind):
    """Rows in the random order of the stage (blind) or by locality and name."""
    if not blind:
        return sorted(rows, key=lambda r: (r['locality'], r['name']))
    pos = {sid: k for k, sid in enumerate(order([r['id'] for r in rows], paths.set_name, stage))}
    return sorted(rows, key=lambda r: pos[r['id']])


def mask_payload(d, code):
    """Hide what identifies the valve in a window payload."""
    d.update({'locality': code, 'name': '(blind)', 'deformed': '', 'localities': [], 'loc_filter': 'all'})
    if 'sid' in d:
        d['sid'] = code
    return d


def meta(paths):
    """Seeds of every stage for run_meta.json."""
    return {'blind_codes_seed': seed_for(paths.set_name, 'codes'),
            'order_seeds': {s: seed_for(paths.set_name, s) for s in STAGES}}
