"""
manifest.py
===========
Bookkeeping shared by all notebooks: valve ids, the input set (selection.csv,
frozen input_manifest.csv with SHA1 hashes), run_meta.json, the shared exclusion
list, the logs and the overview table valves_master.csv.

Valve id (sid) = '<locality>__<crop name without extension>', the same in every
step and in every TPS file (ID=).
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

from lm_config import IMG_EXT, SCHEME_VERSION, N_PER_SIDE, code_version

SELECTION_REQUIRED = ['name', 'locality']


def sid_of(locality, name):
    return f'{locality}__{Path(str(name)).stem}'


def now():
    return datetime.now().isoformat(timespec='seconds')


def read_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns=None):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or (list(dict.fromkeys(k for r in rows for k in r)) if rows else [])
    tmp = p.with_suffix(p.suffix + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, '') for c in columns})
    tmp.replace(p)


def log_row(path, header, row):
    """Append one row (with a time stamp) to a log csv."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['time'] + list(header))
        w.writerow([now()] + list(row))


def sha1_file(path, chunk=1 << 20):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Input set
# ----------------------------------------------------------------------------
def list_images(input_dir):
    d = Path(input_dir)
    return sorted(p for p in d.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXT
                  and len(p.relative_to(d).parts) == 2)


def copy_set(source_dir, input_dir):
    """Copy a selection folder from the crop project (verified_expert/ or
    verified_random_.../) into input/<SET_NAME>/. Refuses to copy into an existing set."""
    src, dst = Path(source_dir), Path(input_dir)
    if not (src / 'selection.csv').exists():
        raise FileNotFoundError(f'{src} has no selection.csv - is it a selection folder from the crop project?')
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f'{dst} already exists and is not empty. Choose a new SET_NAME.')
    shutil.copytree(src, dst, dirs_exist_ok=True)
    return len(list_images(dst))


def check_set(input_dir, require_equal_n=True):
    """Check the structure of an input set against its selection.csv.
    Returns (rows, problems, per_locality counts). Problems are strings; empty = OK."""
    d = Path(input_dir)
    problems = []
    sel = read_csv(d / 'selection.csv')
    if not sel:
        return [], [f'missing or empty {d / "selection.csv"}'], {}
    missing_cols = [c for c in SELECTION_REQUIRED if c not in sel[0]]
    if missing_cols:
        problems.append(f'selection.csv lacks columns {missing_cols}')
        return sel, problems, {}
    on_disk = {(p.parent.name, p.name) for p in list_images(d)}
    listed = {(r['locality'], r['name']) for r in sel}
    for loc, name in sorted(listed - on_disk):
        problems.append(f'listed but missing on disk: {loc}/{name}')
    for loc, name in sorted(on_disk - listed):
        problems.append(f'on disk but not in selection.csv: {loc}/{name}')
    dup = [k for k, v in Counter((r['locality'], r['name']) for r in sel).items() if v > 1]
    for loc, name in dup:
        problems.append(f'duplicate row in selection.csv: {loc}/{name}')
    per_loc = dict(sorted(Counter(r['locality'] for r in sel).items()))
    if require_equal_n and len(set(per_loc.values())) > 1:
        problems.append(f'unequal number of valves per locality: {per_loc}')
    return sel, problems, per_loc


def build_input_manifest(input_dir):
    """Freeze the set: one row per image with size, SHA1 and pixel size."""
    import cv2
    d = Path(input_dir)
    rows = []
    for p in list_images(d):
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        h, w = (im.shape[:2] if im is not None else ('', ''))
        rows.append({'sid': sid_of(p.parent.name, p.name), 'locality': p.parent.name, 'name': p.name,
                     'bytes': p.stat().st_size, 'sha1': sha1_file(p), 'width': w, 'height': h})
    write_csv(d / 'input_manifest.csv', rows)
    return rows


def verify_input(input_dir, full=False):
    """Compare the set on disk with input_manifest.csv. full=False checks names and
    sizes (fast, every notebook), full=True also the SHA1 (step 00).
    Raises RuntimeError when the set changed after it was frozen."""
    d = Path(input_dir)
    man = read_csv(d / 'input_manifest.csv')
    if not man:
        raise RuntimeError(f'{d}/input_manifest.csv is missing - run notebook 00 first.')
    now_files = {(p.parent.name, p.name): p for p in list_images(d)}
    bad = []
    for r in man:
        p = now_files.pop((r['locality'], r['name']), None)
        if p is None:
            bad.append(f"missing: {r['locality']}/{r['name']}")
        elif str(p.stat().st_size) != str(r['bytes']):
            bad.append(f"changed size: {r['locality']}/{r['name']}")
        elif full and sha1_file(p) != r['sha1']:
            bad.append(f"changed content: {r['locality']}/{r['name']}")
    bad += [f'new file: {k[0]}/{k[1]}' for k in now_files]
    if bad:
        raise RuntimeError('The input set changed after it was frozen (notebook 00):\n  '
                           + '\n  '.join(bad[:20]) + ('\n  ...' if len(bad) > 20 else '')
                           + '\nMake a NEW set instead of changing this one.')
    return len(man)


def selection_by_sid(input_dir):
    return {sid_of(r['locality'], r['name']): r for r in read_csv(Path(input_dir) / 'selection.csv')}


def write_run_meta(paths, extra=None):
    """run_meta.json: what this set is and how it is processed. Existing keys are
    kept; every step adds its own parameters under its own key."""
    p = Path(paths.run_meta)
    meta = json.loads(p.read_text()) if p.exists() else {}
    meta.setdefault('set_name', paths.set_name)
    meta.setdefault('created', now())
    meta['scheme'] = SCHEME_VERSION
    meta['n_per_side'] = N_PER_SIDE
    meta.setdefault('code_versions', {})
    if extra:
        for k, v in extra.items():
            meta[k] = v
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


def stamp_step(paths, step, params):
    """Record the parameters and the code version a step ran with."""
    meta = json.loads(Path(paths.run_meta).read_text()) if Path(paths.run_meta).exists() else {}
    meta.setdefault('steps', {})[step] = {'time': now(), 'code_version': code_version(paths.code), **params}
    return write_run_meta(paths, meta)


# ----------------------------------------------------------------------------
# Shared exclusions (one list for all steps and both orientations)
# ----------------------------------------------------------------------------
def excluded(paths):
    f = Path(paths.excluded)
    return set(x.strip() for x in f.read_text().split() if x.strip()) if f.exists() else set()


def set_excluded(paths, sid, on, stage='', reason=''):
    s = excluded(paths)
    (s.add if on else s.discard)(sid)
    Path(paths.excluded).parent.mkdir(parents=True, exist_ok=True)
    Path(paths.excluded).write_text('\n'.join(sorted(s)) + ('\n' if s else ''))
    log_row(paths.exclusion_log, ['id', 'stage', 'action', 'reason'],
            [sid, stage, 'exclude' if on else 'include', reason])


# ----------------------------------------------------------------------------
# Overview (MAIN)
# ----------------------------------------------------------------------------
def build_master(paths, verbose=True):
    """valves_master.csv: one row per valve with its state in every step."""
    sel = selection_by_sid(paths.input)
    auto = {r['id']: r for r in read_csv(paths.outline_auto / 'manifest.csv')}
    outl = {r['id']: r for r in read_csv(paths.outline / 'manifest.csv')}
    icw = {r['id']: r for r in read_csv(paths.internal('CW') / 'manifest_internal.csv')}
    iccw = {r['id']: r for r in read_csv(paths.internal('CCW') / 'manifest_internal.csv')}
    vcw = {r['id']: r for r in read_csv(paths.verified('CW') / 'manifest_verified.csv')}
    vccw = {r['id']: r for r in read_csv(paths.verified('CCW') / 'manifest_verified.csv')}
    excl = excluded(paths)
    ids = sorted(set(sel) | set(auto) | set(outl) | set(icw) | set(iccw) | excl)
    rows = []
    for sid in ids:
        s = sel.get(sid, {})
        rows.append({
            'id': sid, 'locality': s.get('locality') or sid.split('__')[0],
            'name': s.get('name') or sid.split('__', 1)[-1],
            'deformed': s.get('deformed', ''), 'deform_types': s.get('deform_types', ''),
            'auto': auto.get(sid, {}).get('status', ''), 'apex_dev_px': auto.get(sid, {}).get('apex_dev_px', ''),
            'outline': outl.get(sid, {}).get('status', ''),
            'internal_cw': icw.get(sid, {}).get('status', ''), 'internal_ccw': iccw.get(sid, {}).get('status', ''),
            'verified_cw': vcw.get(sid, {}).get('status', ''), 'verified_ccw': vccw.get(sid, {}).get('status', ''),
            'max_dev_px': (vcw.get(sid) or vccw.get(sid) or {}).get('max_dev', ''),
            'excluded': 'yes' if sid in excl else '',
        })
    write_csv(paths.master, rows)
    if verbose:
        c = lambda k, v: sum(1 for r in rows if r[k] == v)
        print(f'valves_master.csv: {len(rows)} valves -> {paths.master}')
        print(f"  01 auto     : ok {c('auto', 'ok')} | review {c('auto', 'review')} | fail {c('auto', 'fail')}")
        print(f"  02 outline  : accepted {c('outline', 'accepted')} | corrected {c('outline', 'corrected')}")
        print(f"  03 internal : CW done {c('internal_cw', 'done')} | CCW done {c('internal_ccw', 'done')}")
        print(f"  04 verified : CW {c('verified_cw', 'verified')} | CCW {c('verified_ccw', 'verified')}")
        print(f"  excluded    : {len(excl)}")
    return rows


def env_versions(sam_path=None):
    """Library versions, the GPU and the SHA1 of the SAM checkpoint -> run_meta.json."""
    import platform
    out = {'python': platform.python_version()}
    for mod in ('numpy', 'cv2', 'scipy', 'torch', 'ultralytics'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = ''
    try:
        import torch
        out['device'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    except Exception:
        out['device'] = ''
    if sam_path and Path(sam_path).exists():
        out['sam_checkpoint'] = Path(sam_path).name
        out['sam_sha1'] = sha1_file(sam_path)
    return out
