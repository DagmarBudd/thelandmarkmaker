"""
export_r.py
===========
Step 06: the data for R (geomorph), tpsDig2 and tpsRelw, everything in CW order.

SOURCE (which 68-point files are exported):
    'gross_only'  05_me/gross_only_<cw|ccw>  raw clicks + Fixator fixes > 6 px (recommended)
    'verified'    04_verified_<cw|ccw>       everything saved in the Fixator
    'raw'         03_internal_<cw|ccw>       the raw clicks

Output: 06_export_r/<SOURCE>/ALL/        all valves together
        06_export_r/<SOURCE>/<locality>/ only the valves of that locality
Every folder has the same file names:
    cw.tps              CW replicate
    ccw_as_cw.tps       CCW replicate, reordered to CW (coordinates untouched)
    ccw.tps             CCW replicate in its own CCW order (tpsDig2 check only, not for R)
    mean.tps            mean of the two replicates per valve = the dataset for the analysis
    replicates.tps      both replicates, ID=<id>__CW / <id>__CCW (for ME in geomorph)
    specimens.csv       one row per valve, same order as mean.tps (locality, deformed, ...)
    replicates.csv      one row per specimen of replicates.tps
    pairs.csv           object-symmetry pairs (CW, 1-based)
    sliders.csv         sliding semilandmarks (before, slide, after), 1-based, apices fixed
    sliders_tpsrelw.nts the same sliders for tpsRelw
    scheme.json, load_in_R.R, README.txt (what the folder is, counts per locality, what each file is for)
    img/<crop>.png      the crop images (copy_images=True); IMAGE=img\\<crop>.png in every TPS record,
                        so tpsDig2 finds them (relative to the TPS file)

Checks: a valve is exported only when both replicates exist and it is not excluded;
after reordering, the CCW outline must equal the CW outline (both come from 02),
otherwise the export stops and names the valves.

SCALE in every record = um per pixel when known (geomorph multiplies the
coordinates by it), otherwise 1 and the data stay in pixels.
"""
from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

import manifest as M
import scheme as S
import tps_io as T
import tpsrelw_sliders as TS
from lm_config import N_INTERNAL, N_PER_SIDE, N_TOTAL, SCHEME_VERSION

SOURCES = ('gross_only', 'verified', 'raw')
ALL = 'ALL'
IMG_DIR = 'img'      # subfolder for the crop images in every export folder ('' = next to the TPS files)
IMG_SEP = '\\'       # Windows separator in IMAGE= (tpsDig2 2.32 does not find 'img/<crop>')
GROUP_FILES = ('cw.tps', 'ccw_as_cw.tps', 'ccw.tps', 'mean.tps', 'replicates.tps', 'specimens.csv', 'replicates.csv',
               'pairs.csv', 'sliders.csv', 'sliders_tpsrelw.nts', 'scheme.json', 'load_in_R.R', 'README.txt')


def source_dir(paths, source, orient):
    if source == 'gross_only':
        return Path(paths.me) / f'gross_only_{orient.lower()}'
    if source == 'verified':
        return Path(paths.verified(orient))
    if source == 'raw':
        return Path(paths.internal(orient))
    raise ValueError(f'SOURCE must be one of {SOURCES}')


def _load(d):
    out = {}
    for t in sorted(Path(d).glob('*/*.tps')):
        pts, meta, _ = T.read_tps(t)
        if len(pts) == N_TOTAL and meta.get('ORDER') == 'internal_first':
            out[meta['ID']] = (pts, meta)
    return out


def _rec(pts, image, sid, scale):
    return '\n'.join([f'LM={len(pts)}'] + [f'{x:.4f} {y:.4f}' for x, y in pts]
                     + [f'IMAGE={image}', f'ID={sid}', f'SCALE={scale}'])


def _write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n\n'.join(recs) + ('\n' if recs else ''))
    return len(recs)


R_SNIPPET = r'''# Load the export in R (geomorph)
library(geomorph)
d   <- "%DIR%"                       # folder of this export
X   <- readland.tps(file.path(d, "mean.tps"), specID = "ID", readcurves = FALSE, warnmsg = FALSE)
sp  <- read.csv(file.path(d, "specimens.csv"), stringsAsFactors = FALSE)
stopifnot(identical(dimnames(X)[[3]], sp$id))          # same order
sl  <- as.matrix(read.csv(file.path(d, "sliders.csv")))  # before, slide, after
pr  <- read.csv(file.path(d, "pairs.csv"))
gpa <- gpagen(X, curves = sl, ProcD = FALSE)             # bending energy sliding
# Object symmetry (valve as one object): bilat.symmetry(gpa$coords, ind = sp$id,
#   object.sym = TRUE, land.pairs = as.matrix(pr))  - needs replicates or a mirrored copy.
# Measurement error with both replicates:
# R  <- readland.tps(file.path(d, "replicates.tps"), specID = "ID", warnmsg = FALSE)
# rp <- read.csv(file.path(d, "replicates.csv"))
# g2 <- gpagen(R, curves = sl)
# procD.lm(g2$coords ~ factor(rp$specimen), iter = 999)  # ME % from the mean squares
'''


def _move_old_layout(out):
    """Files of the old layout (everything directly in <SOURCE>/, plus by_locality/) are moved to
    _old_layout_<time>/ so they cannot be mixed up with the new folders. Nothing is deleted."""
    old = [out / f for f in GROUP_FILES if (out / f).is_file()]
    if (out / 'by_locality').is_dir():
        old.append(out / 'by_locality')
    if not old:
        return
    dest = out / ('_old_layout_' + M.now().replace(':', '').replace(' ', '_').replace('-', ''))
    dest.mkdir(parents=True, exist_ok=True)
    for f in old:
        f.rename(dest / f.name)
    print(f'  old layout moved to {dest.name}/ ({len(old)} items)')


def _write_group(d, rows, label, info, n=N_PER_SIDE, copy_images=True):
    """All export files for one group of valves (ALL or one locality), same names in every folder."""
    d.mkdir(parents=True, exist_ok=True)
    names = [r['img'] for r in rows]
    if copy_images and len(set(names)) < len(names):
        print(f'  !! {label}: two valves share an image name, images not copied here '
              '(use the locality folders for tpsDig2)')
        copy_images = False
    pre = f'{IMG_DIR}{IMG_SEP}' if (copy_images and IMG_DIR) else ''

    def rec(r, key):
        pts, rid = r[key]
        return _rec(pts, pre + r['img'], rid, info['scale'])

    _write(d / 'cw.tps', [rec(r, 'cw') for r in rows])
    _write(d / 'ccw_as_cw.tps', [rec(r, 'ccw') for r in rows])
    _write(d / 'ccw.tps', [rec(r, 'ccw_orig') for r in rows])      # CCW click order, for the tpsDig2 check only
    _write(d / 'mean.tps', [rec(r, 'mean') for r in rows])
    _write(d / 'replicates.tps', [_rec(p, pre + r['img'], rid, info['scale']) for r in rows for p, rid in r['rep']])
    M.write_csv(d / 'specimens.csv', [r['spec'] for r in rows])
    M.write_csv(d / 'replicates.csv', [x for r in rows for x in r['reps']])
    M.write_csv(d / 'pairs.csv', [{'right': x, 'left': y} for x, y in S.pairs68('CW', n)], ['right', 'left'])
    M.write_csv(d / 'sliders.csv', [{'before': x, 'slide': y, 'after': z} for x, y, z in S.sliders68(n)],
                ['before', 'slide', 'after'])
    (d / 'sliders_tpsrelw.nts').write_text(TS.sliders_nts_text(n))
    sch = S.scheme_dict('CW', n)
    sch.update({'scheme_version': SCHEME_VERSION, 'source': info['source'], 'scale': info['scale'],
                'units': 'um' if info['um_per_px'] else 'px', 'y_axis': 'TPS: y = (H - 1) - y_image',
                'labels': S.labels68('CW', n), 'group': label})
    (d / 'scheme.json').write_text(json.dumps(sch, indent=2, ensure_ascii=False))
    (d / 'load_in_R.R').write_text(R_SNIPPET.replace('%DIR%', str(d)))
    locs = sorted({r['loc'] for r in rows})
    if copy_images:
        missing = 0
        (d / IMG_DIR).mkdir(exist_ok=True) if IMG_DIR else None
        for r in rows:
            src, dst = r['img_src'], (d / IMG_DIR if IMG_DIR else d) / r['img']
            if not src.is_file():
                missing += 1
                continue
            if not (dst.is_file() and dst.stat().st_size == src.stat().st_size):
                shutil.copy2(src, dst)
        if missing:
            print(f'  !! {label}: {missing} images not found in input/ (IMAGE= names)')
    (d / 'README.txt').write_text(
        f'thelandmarkmaker_project export | set {info["set"]} | source {info["source"]} | group {label} | {M.now()}\n'
        f'{len(rows)} valves, 68 points each, CW order, internal first (1-6), outline 7-68.\n'
        f'Localities: {", ".join(locs)}\n'
        'Folders: ALL/ = all valves; <locality>/ = only that locality, the same file names.\n'
        f'SCALE={info["scale"]} ({"um per px" if info["um_per_px"] else "no calibration, pixels"}).\n'
        f'Whole set per locality: {info["per_loc"]}\n'
        f'Excluded: {info["excluded"]} | only one replicate (not exported): {info["only_one"]}\n'
        'mean.tps = mean of CW and CCW per valve (analysis); replicates.tps = both (measurement error);\n'
        'cw.tps and ccw_as_cw.tps = the replicates separately (checks in tpsDig2 / tpsRelw);\n'
        'ccw.tps = the CCW replicate in its own CCW click order (tpsDig2 check only, not for R);\n'
        + (f'the crop images are in {IMG_DIR}/ (IMAGE={IMG_DIR}{IMG_SEP}<crop>), tpsDig2 finds them relative to the TPS file.\n'
           if copy_images else 'no images in this folder (IMAGE=<crop> only).\n') +
        'tpsRelw: Data = cw.tps (or ccw_as_cw.tps, mean.tps), Sliders = sliders_tpsrelw.nts.\n')
    return d


def run_export(paths, source='gross_only', um_per_px=None, n=N_PER_SIDE, verbose=True, copy_images=True):
    if source not in SOURCES:
        raise ValueError(f'SOURCE must be one of {SOURCES}')
    cw_d, ccw_d = source_dir(paths, source, 'CW'), source_dir(paths, source, 'CCW')
    for d in (cw_d, ccw_d):
        if not d.exists():
            raise RuntimeError(f'{d} does not exist - run the step that makes it first '
                               f"({'04 Fixator and then 05' if source == 'gross_only' else '04 Fixator' if source == 'verified' else '03'}).")
    cw, ccw = _load(cw_d), _load(ccw_d)
    excl = M.excluded(paths)
    sel = M.selection_by_sid(paths.input)
    sids = sorted((set(cw) & set(ccw)) - excl)
    only = sorted((set(cw) ^ set(ccw)) - excl)
    if not sids:
        raise RuntimeError('no valve has both replicates')

    scale = float(um_per_px) if um_per_px else 1.0
    out = Path(paths.export) / source
    out.mkdir(parents=True, exist_ok=True)
    rows = []          # one dict per valve: locality, the four TPS records, specimen row, replicate rows
    bad = []
    for s in sids:
        a, meta = cw[s]
        b = S.ccw_to_cw(ccw[s][0], n)
        if np.abs(a[N_INTERNAL:] - b[N_INTERNAL:]).max() > 0.01:
            bad.append(s)
            continue
        img = meta.get('IMAGE', '')
        m = (a + b) / 2
        loc = s.split('__')[0]
        r = sel.get(s, {})
        cs = float(np.sqrt(((m - m.mean(0)) ** 2).sum()))
        rows.append({
            'loc': loc, 'img': img, 'img_src': Path(paths.input) / loc / img,
            'cw': (a, s), 'ccw': (b, s), 'ccw_orig': (np.asarray(ccw[s][0]), s), 'mean': (m, s),
            'rep': [(a, f'{s}__CW'), (b, f'{s}__CCW')],
            'spec': {'id': s, 'locality': loc, 'name': r.get('name', ''), 'image': img,
                     'deformed': r.get('deformed', ''), 'deform_types': r.get('deform_types', ''),
                     'raphe_side': r.get('raphe_side', ''), 'selection_type': r.get('selection_type', ''),
                     'centroid_size_px': round(cs, 2),
                     'centroid_size_um': round(cs * um_per_px, 3) if um_per_px else '',
                     'internal_cw_ccw_max_px': round(float(np.sqrt(((a[:N_INTERNAL] - b[:N_INTERNAL]) ** 2)
                                                                    .sum(1)).max()), 2),
                     'length_px': r.get('length_px', ''), 'width_px': r.get('width_px', ''),
                     'length_um': r.get('length_um', ''), 'width_um': r.get('width_um', '')},
            'reps': [{'rep_id': f'{s}__CW', 'specimen': s, 'replicate': 'CW', 'locality': loc},
                     {'rep_id': f'{s}__CCW', 'specimen': s, 'replicate': 'CCW', 'locality': loc}],
        })
    if bad:
        raise RuntimeError(f'{len(bad)} valves have different outlines in CW and CCW (outline changed in 02 '
                           f'after clicking?): {bad[:10]}. Re-save them in notebook 03 and redo 04/05.')

    _move_old_layout(out)
    groups = defaultdict(list)
    for row in rows:
        groups[row['loc']].append(row)
    per_loc = {k: len(v) for k, v in sorted(groups.items())}
    info = {'set': paths.set_name, 'source': source, 'scale': scale, 'um_per_px': um_per_px,
            'excluded': len(excl), 'only_one': len(only), 'per_loc': per_loc}
    _write_group(out / ALL, rows, ALL, info, n, copy_images)
    for loc, grp in sorted(groups.items()):
        _write_group(out / loc, grp, loc, info, n, copy_images)
    n_total = len(rows)
    M.stamp_step(paths, f'06_export_{source}', {'n': n_total, 'um_per_px': um_per_px, 'per_locality': per_loc,
                                                 'layout': 'ALL + one folder per locality'})
    if verbose:
        print(f'export ({source}): {n_total} valves -> {out}')
        print(f'  folders: {ALL}/ (all valves) + ' + ', '.join(f'{k}/' for k in per_loc))
        print(f'  per locality: {per_loc}')
        if len(set(per_loc.values())) > 1:
            print('  !! unequal numbers per locality (exclusions) - keep it in mind for the analysis')
        if only:
            print(f'  !! {len(only)} valves have only one replicate and were left out: {only[:8]}')
        print(f"  SCALE = {scale} ({'um/px' if um_per_px else 'pixels, no calibration yet'})")
    return out
