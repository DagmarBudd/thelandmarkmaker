"""
checks.py
=========
Geometric check of the 6 internal points (used when saving in 03 and 04) and the
read-only sanity check of a whole set (MAIN, before 05 and 06).

Internal point rules (image coordinates, apical axis = apex_top -> apex_bot of the outline):
  * HP and DP lie RIGHT of the axis, HL and DL LEFT of it (P = right, L = left);
  * HP above DP, HL above DL, raphe_top above raphe_bot (along the axis);
  * all 6 points lie inside the outline (tolerance INSIDE_TOL_PX).
The raphe ends are not checked for the side: they lie near the axis and are deflected
towards the raphe side on purpose.

The most likely error these rules catch: clicking in the CW order during the CCW
session (or the other way round), which swaps HP<->HL and DP<->DL.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import manifest as M
import scheme as S
import tps_io as T
from lm_config import N_INTERNAL, N_PER_SIDE, N_TOTAL

INSIDE_TOL_PX = 3.0
SIDE = {'HP': 1, 'DP': 1, 'HL': -1, 'DL': -1}
ABOVE = [('HP', 'DP'), ('HL', 'DL'), ('raphe_top', 'raphe_bot')]


def _axis(outline, n=N_PER_SIDE):
    a = np.asarray(outline[0], float)
    b = np.asarray(outline[n + 1], float)
    d = b - a
    d = d / (np.linalg.norm(d) + 1e-12)
    nrm = np.array([d[1], -d[0]])          # image coords (y down): +nrm = right of a top->bottom axis
    # make sure +nrm points to larger x for a roughly vertical axis
    if nrm[0] < 0:
        nrm = -nrm
    return a, d, nrm


def internal_problems(named, outline, n=N_PER_SIDE, inside_tol=INSIDE_TOL_PX):
    """named = {label: (x, y)} in image coordinates, outline = 62 points (either order,
    apex_top at 0, apex_bot at n+1). Returns a list of (kind, message); empty = OK."""
    out = []
    P = {k: np.asarray(v, float) for k, v in named.items()}
    a, d, nrm = _axis(outline, n)
    for lab, sign in SIDE.items():
        s = float((P[lab] - a) @ nrm)
        if s * sign <= 0:
            want, got = ('right', 'left') if sign > 0 else ('left', 'right')
            out.append(('side', f'{lab} is {got} of the apical axis (must be {want}) - check the click order'))
    for up, dn in ABOVE:
        if float((P[up] - a) @ d) >= float((P[dn] - a) @ d):
            out.append(('order', f'{up} is not above {dn} - check the click order'))
    poly = np.asarray(outline, np.float32).reshape(-1, 1, 2)
    for lab, p in P.items():
        if cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), True) < -inside_tol:
            out.append(('inside', f'{lab} lies outside the outline'))
    return out


def problems_text(probs):
    return '; '.join(m for _, m in probs)


# ----------------------------------------------------------------------------
# Sanity check of a whole set (read-only)
# ----------------------------------------------------------------------------
def _sizes(paths):
    return {r['sid']: (int(r['width']), int(r['height'])) for r in M.read_csv(paths.input_manifest)
            if str(r.get('height', '')).strip()}


def _load(d, sizes):
    out = {}
    for f in sorted(Path(d).glob('*/*.tps')):
        pts, meta, _ = T.read_tps(f)
        sid = meta.get('ID', '')
        if sid not in sizes:
            continue
        W, H = sizes[sid]
        out[sid] = (T.to_img(pts, H), meta, W, H)
    return out


def sanity(paths, apex_tol=15.0, length_tol=0.05, show=5):
    """Read-only check of one set; prints OK / !! per check and returns {check: [items]}."""
    import win_internal as WI
    R = defaultdict(list)
    try:
        M.verify_input(paths.input, full=True)
    except RuntimeError as e:
        R['input'].append(str(e).splitlines()[0])
    sizes = _sizes(paths)
    excl = M.excluded(paths)
    sel = M.selection_by_sid(paths.input)

    # 02 outline: apex deviation and length against the crop-project clicks
    outl = {r['id']: r for r in M.read_csv(Path(paths.outline) / 'manifest.csv')}
    for sid, r in outl.items():
        if sid in excl or r['status'] not in ('accepted', 'corrected'):
            continue
        ad = r.get('apex_dev_px', '')
        if r['status'] == 'accepted' and ad not in ('', None) and float(ad) > apex_tol:
            R['apex_dev'].append((sid, float(ad)))
        f = Path(paths.outline) / r['locality'] / f"{Path(r['name']).stem}.tps"
        lp = sel.get(sid, {}).get('length_px', '')
        if f.exists() and lp not in ('', None) and sid in sizes:
            p, _ = T.read_img_points(f, sizes[sid][1])
            L = float(np.hypot(*(p[0] - p[N_PER_SIDE + 1])))
            if abs(L / float(lp) - 1) > length_tol:
                R['length'].append((sid, round(L, 1), float(lp)))

    # 03 raw clicks (and 04 verified files): points, geometry
    done = {}
    for o in ('CW', 'CCW'):
        man = {r['id']: r['status'] for r in M.read_csv(Path(paths.internal(o)) / 'manifest_internal.csv')}
        done[o] = {s for s, st in man.items() if st == 'done'}
        for src, d in (('raw', paths.internal(o)), ('verified', paths.verified(o))):
            for sid, (p, meta, W, H) in _load(d, sizes).items():
                if sid in excl:
                    continue
                tag = f'{src} {o}'
                if len(p) != N_TOTAL or meta.get('ORDER') != 'internal_first':
                    R['points'].append((sid, tag, f'{len(p)} points'))
                    continue
                if not np.isfinite(p).all() or (p < -1).any() or (p[:, 0] > W).any() or (p[:, 1] > H).any():
                    R['points'].append((sid, tag, 'NaN or outside the image'))
                    continue
                names = S.internal_order(o)
                named = {names[j]: p[j] for j in range(N_INTERNAL)}
                for kind, msg in internal_problems(named, p[N_INTERNAL:]):
                    R[{'side': 'internal_side', 'order': 'internal_order', 'inside': 'inside_outline'}[kind]].append(
                        (sid, tag, msg))
        for sid in WI.outline_sync(paths, o):
            R['outline_sync'].append((sid, o))

    # one replicate only (both sessions started)
    if done['CW'] and done['CCW']:
        for sid in sorted((done['CW'] ^ done['CCW']) - excl):
            R['one_replicate'].append((sid, 'CW only' if sid in done['CW'] else 'CCW only'))

    # exclusions without a reason
    for r in M.read_csv(paths.exclusion_log):
        if r.get('action') == 'exclude' and not str(r.get('reason', '')).strip():
            R['exclusion_reason'].append(r['id'])

    # Fixator: one save that moved 3+ points = a full re-click, not a fix of the wrong point
    log = M.read_csv(paths.fixator_log)
    for k in range(0, len(log) - N_INTERNAL + 1, N_INTERNAL):        # 6 rows per save
        blk = log[k:k + N_INTERNAL]
        moved = [r['landmark'] for r in blk if r.get('class') not in ('unchanged', '')]
        if len(moved) >= 3 and blk[-1]['id'] not in excl:
            R['fixator_many'].append((blk[0]['id'], blk[0]['orient'], moved))

    checks = ['input', 'points', 'internal_side', 'internal_order', 'inside_outline', 'outline_sync',
              'one_replicate', 'apex_dev', 'length', 'exclusion_reason', 'fixator_many']
    print(f'=== sanity check: {paths.set_name} ===')
    for c in checks:
        v = R.get(c, [])
        print(f"{'OK' if not v else '!!'} {c:18} {len(v):4}" + (f'   e.g. {v[:show]}' if v else ''))

    nfix = sum(r.get('class') not in ('unchanged', '') for r in log)
    if log:
        print(f'   (info) Fixator log: {nfix} moved points in {len(log) // N_INTERNAL} saves')
    # per locality: valves with both replicates, not excluded
    both = (done['CW'] & done['CCW']) - excl
    per = Counter(s.split('__')[0] for s in both)
    tot = Counter(s.split('__')[0] for s in sizes)
    print('valves with CW + CCW (not excluded) per locality:')
    for loc in sorted(tot):
        print(f'   {loc:32} {per.get(loc, 0):3} / {tot[loc]}')
    return dict(R)
