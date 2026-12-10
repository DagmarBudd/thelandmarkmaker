"""
me.py
=====
Step 05: measurement error (ME) of the 6 internal landmarks.

Honest replicates = the RAW clicks of step 03 (03_internal_cw, 03_internal_ccw).
The Fixator (04) shows CW and CCW side by side, so its re-clicked points are no
longer independent; ME from 04 alone would be biased low. This step reports ME for
    raw            03 CW vs 03 CCW                         (the number for the thesis)
    verified       04 CW vs 04 CCW                         (for comparison only)
    gross_only     raw + the points fixed in the Fixator: every point moved by more
                   than fix_min_px (default 6 px = the green zone). A fix of a wrong
                   structure (e.g. the neighbouring stria, ~14 px) is always larger;
                   moves <= fix_min_px are accidental nudges and keep the raw click.
gross_px only splits the applied fixes into small / large for the report.

Outputs (05_me/):
    me_summary.csv            Procrustes ANOVA (2 replicates): MS, F, ICC, ME % (Yezerinac 1992),
                              mean CW-CCW distance in px, % of centroid size and um (if calibrated)
    me_by_landmark.csv        per landmark
    me_by_locality.csv        raw data per locality
    corrections.csv           one row per corrected point
    corrections_by_valve.csv
    gross_only_cw/, gross_only_ccw/   68-point files: raw + Fixator fixes
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import manifest as M
import scheme as S
import tps_io as T
from lm_config import N_INTERNAL, N_TOTAL

CW_NAMES = S.INTERNAL_CW


def load_dir(d):
    """{sid: (pts 68 in TPS coordinates, meta, path relative to d)} for <loc>/<stem>.tps."""
    out = {}
    d = Path(d)
    if not d.exists():
        return out
    for t in sorted(d.glob('*/*.tps')):
        pts, meta, _ = T.read_tps(t)
        if len(pts) != N_TOTAL or meta.get('ORDER') != 'internal_first':
            continue
        out[meta.get('ID') or M.sid_of(t.parent.name, t.stem)] = (pts, meta, t.relative_to(d))
    return out


# ----------------------------------------------------------------------------
# Procrustes ANOVA with 2 replicates
# ----------------------------------------------------------------------------
def _center_scale(X):
    C = X - X.mean(axis=1, keepdims=True)
    cs = np.sqrt((C ** 2).sum(axis=(1, 2)))
    return C / cs[:, None, None], cs


def _rotate_onto(Y, X):
    H = np.einsum('nij,nik->njk', Y, X)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum('nij,njk->nik', U, Vt)))
    D = np.zeros_like(U)
    D[:, 0, 0] = 1
    D[:, 1, 1] = d
    R = np.einsum('nij,njk,nkl->nil', U, D, Vt)
    return np.einsum('nij,njk->nik', Y, R)


def gpa(X, it=50, tol=1e-10):
    Y, _ = _center_scale(X)
    cons = Y[0].copy()
    for _ in range(it):
        Y = _rotate_onto(Y, np.broadcast_to(cons, Y.shape))
        new = Y.mean(0)
        new -= new.mean(0)
        new /= np.sqrt((new ** 2).sum())
        done = np.sqrt(((new - cons) ** 2).sum()) < tol
        cons = new
        if done:
            break
    return Y


def procrustes_anova(A, B):
    """A, B: (N, P, 2) replicates of the same N specimens.
    ME % = s2_within / (s2_within + s2_among), s2_among = (MS_ind - MS_err) / 2
    (Yezerinac et al. 1992). ME_pct_simple = MS_err / (MS_err + MS_ind) is also
    given because some papers report it; it is about half of the standard value."""
    N, P, _ = A.shape
    Y = gpa(np.concatenate([A, B]))
    Ya, Yb = Y[:N], Y[N:]
    mean_i = (Ya + Yb) / 2
    grand = Y.mean(0)
    ss_ind = 2 * float(((mean_i - grand) ** 2).sum())
    ss_err = float(((Ya - mean_i) ** 2).sum() + ((Yb - mean_i) ** 2).sum())
    dim = 2 * P - 4
    df_ind, df_err = (N - 1) * dim, N * dim
    ms_ind, ms_err = ss_ind / df_ind, ss_err / df_err
    s2_among = max((ms_ind - ms_err) / 2, 0.0)
    return {'N': N, 'P': P, 'MS_ind': ms_ind, 'MS_err': ms_err, 'F': ms_ind / ms_err if ms_err else math.inf,
            'ICC': (ms_ind - ms_err) / (ms_ind + ms_err) if (ms_ind + ms_err) else float('nan'),
            'ME_pct': 100 * ms_err / (ms_err + s2_among) if (ms_err + s2_among) else 0.0,
            'ME_pct_simple': 100 * ms_err / (ms_err + ms_ind) if (ms_err + ms_ind) else 0.0}


def centroid_size(P):
    return float(np.sqrt(((P - P.mean(0)) ** 2).sum()))


# ----------------------------------------------------------------------------
def run_me(paths, gross_px=15.0, fine_min_px=0.5, um_per_px=None, verbose=True, fix_min_px=6.0):
    out = Path(paths.me)
    out.mkdir(parents=True, exist_ok=True)
    raw = {o: load_dir(paths.internal(o)) for o in ('CW', 'CCW')}
    ver = {o: load_dir(paths.verified(o)) for o in ('CW', 'CCW')}
    excl = M.excluded(paths)
    sel = M.selection_by_sid(paths.input)
    sids = sorted((set(raw['CW']) & set(raw['CCW'])) - excl)
    have_ver = sorted(s for s in sids if s in ver['CW'] and s in ver['CCW'])
    if verbose:
        print(f"raw CW {len(raw['CW'])} | raw CCW {len(raw['CCW'])} | excluded {len(excl)} "
              f"-> valves with both raw replicates: {len(sids)} | of them verified in both: {len(have_ver)}")
    if len(sids) < 3:
        raise RuntimeError('fewer than 3 valves with both CW and CCW clicks - nothing to compute')

    def internal(dset, o, s):
        p = dset[o][s][0][:N_INTERNAL]
        return p[S.INT_PERM] if o == 'CCW' else p           # always CW names order

    def cs_of(s):
        return centroid_size(raw['CW'][s][0])                # 68-point CS in px

    # ---- corrections raw -> verified ----
    corr, by_valve, gross_only = [], [], {'CW': {}, 'CCW': {}}
    for s in have_ver:
        nv = {'id': s, 'locality': s.split('__')[0], 'n_fixed': 0, 'n_large': 0, 'n_ignored': 0,
              'max_shift_px': 0.0}
        for o in ('CW', 'CCW'):
            r, v = internal(raw, o, s), internal(ver, o, s)
            g = r.copy()
            for j, name in enumerate(CW_NAMES):
                d = float(np.hypot(*(v[j] - r[j])))
                if d < fine_min_px:
                    continue
                if d <= fix_min_px:
                    cls = 'ignored'                      # accidental nudge: keep the raw click
                    nv['n_ignored'] += 1
                else:
                    cls = 'large' if d > gross_px else 'small'
                    nv['n_fixed'] += 1
                    nv['n_large'] += cls == 'large'
                    nv['max_shift_px'] = max(nv['max_shift_px'], round(d, 1))
                    g[j] = v[j]
                corr.append({'id': s, 'orient': o, 'landmark': name, 'shift_px': round(d, 2),
                             'shift_pct_cs': round(100 * d / cs_of(s), 3), 'class': cls})
            gross_only[o][s] = g
        by_valve.append(nv)

    # ---- ME for the available datasets ----
    def stack(ids, fn):
        return np.stack([fn('CW', s) for s in ids]), np.stack([fn('CCW', s) for s in ids])

    data = {'raw': (sids, stack(sids, lambda o, s: internal(raw, o, s)))}
    if len(have_ver) >= 3:
        data['raw_same_valves_as_verified'] = (have_ver, stack(have_ver, lambda o, s: internal(raw, o, s)))
        data['verified'] = (have_ver, stack(have_ver, lambda o, s: internal(ver, o, s)))
        data['gross_only'] = (have_ver, stack(have_ver, lambda o, s: gross_only[o][s]))

    summ, lm_rows = [], []
    for name, (ids, (A, B)) in data.items():
        cs = np.array([cs_of(s) for s in ids])
        res = procrustes_anova(A, B)
        d = np.sqrt(((A - B) ** 2).sum(axis=2))               # (N, 6) px
        res.update({'data': name, 'mean_dist_px': round(float(d.mean()), 2),
                    'median_dist_px': round(float(np.median(d)), 2),
                    'mean_dist_pct_cs': round(float((100 * d / cs[:, None]).mean()), 3),
                    'mean_dist_um': round(float(d.mean()) * um_per_px, 3) if um_per_px else ''})
        summ.append(res)
        for j, n in enumerate(CW_NAMES):
            lm_rows.append({'data': name, 'landmark': n, 'mean_px': round(float(d[:, j].mean()), 2),
                            'median_px': round(float(np.median(d[:, j])), 2),
                            'p95_px': round(float(np.percentile(d[:, j], 95)), 2),
                            'max_px': round(float(d[:, j].max()), 2),
                            'mean_pct_cs': round(float((100 * d[:, j] / cs).mean()), 3),
                            'mean_um': round(float(d[:, j].mean()) * um_per_px, 3) if um_per_px else ''})

    # ---- raw ME per locality (needs >= 3 valves) ----
    loc_rows = []
    for loc in sorted({s.split('__')[0] for s in sids}):
        ids = [s for s in sids if s.split('__')[0] == loc]
        if len(ids) < 3:
            continue
        A, B = stack(ids, lambda o, s: internal(raw, o, s))
        r = procrustes_anova(A, B)
        d = np.sqrt(((A - B) ** 2).sum(axis=2))
        loc_rows.append({'locality': loc, 'N': len(ids), 'ICC': round(r['ICC'], 4), 'ME_pct': round(r['ME_pct'], 3),
                         'mean_dist_px': round(float(d.mean()), 2),
                         'n_deformed': sum(sel.get(s, {}).get('deformed') == '1' for s in ids)})

    M.write_csv(out / 'me_summary.csv', summ)
    M.write_csv(out / 'me_by_landmark.csv', lm_rows)
    M.write_csv(out / 'me_by_locality.csv', loc_rows)
    M.write_csv(out / 'corrections.csv', corr, ['id', 'orient', 'landmark', 'shift_px', 'shift_pct_cs', 'class'])
    M.write_csv(out / 'corrections_by_valve.csv', by_valve,
                ['id', 'locality', 'n_fixed', 'n_large', 'n_ignored', 'max_shift_px'])

    # ---- gross-only 68-point files (outline from the verified file) ----
    for o in ('CW', 'CCW'):
        for s in have_ver:
            pts, meta, rel = ver[o][s]
            new = pts.copy()
            g = gross_only[o][s]
            new[:N_INTERNAL] = g[S.INT_PERM] if o == 'CCW' else g     # back to the file's own order
            f = out / f'gross_only_{o.lower()}' / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            tail = [f'{k}={v}' for k, v in meta.items()]
            f.write_text('\n'.join([f'LM={len(new)}'] + [f'{x:.4f} {y:.4f}' for x, y in new] + tail) + '\n')

    M.stamp_step(paths, '05_me', {'gross_px': gross_px, 'fine_min_px': fine_min_px, 'fix_min_px': fix_min_px,
                                  'um_per_px': um_per_px,
                                  'n_raw': len(sids), 'n_verified': len(have_ver)})
    if verbose:
        if by_valve:
            print(f"valves with a Fixator fix: {sum(1 for v in by_valve if v['n_fixed'])}"
                  f"/{len(have_ver)} | fixed points {sum(v['n_fixed'] for v in by_valve)} "
                  f"(of them > {gross_px} px: {sum(v['n_large'] for v in by_valve)}) | ignored moves "
                  f"<= {fix_min_px} px: {sum(v['n_ignored'] for v in by_valve)} (raw click kept)")
        for r in summ:
            print(f"{r['data']:<28} N={r['N']:<4} ICC {r['ICC']:.3f} | ME {r['ME_pct']:.2f} % | "
                  f"CW-CCW mean {r['mean_dist_px']} px = {r['mean_dist_pct_cs']} % CS"
                  + (f" = {r['mean_dist_um']} um" if um_per_px else ''))
        print(f'-> {out}')
    return summ
