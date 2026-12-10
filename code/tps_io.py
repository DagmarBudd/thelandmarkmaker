"""
tps_io.py
=========
Reading and writing TPS files.

Convention (same as phase 1): image coordinates have the origin top-left (y down);
TPS coordinates have the origin bottom-left, so y_tps = (H - 1) - y_img.
Per-valve files carry IMAGE=, ID=<locality>__<name>, SCALE= and, for 68-point
files, ORDER=internal_first (our own marker; removed for R in step 06).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from lm_config import N_INTERNAL, N_OUTLINE


def tps_block(pts_img, img_h, image_name, sid, scale=1.0, order=None):
    """Points in IMAGE coordinates -> one TPS record (text, no trailing newline)."""
    p = np.asarray(pts_img, float).copy()
    p[:, 1] = (img_h - 1) - p[:, 1]
    tail = [f'IMAGE={image_name}', f'ID={sid}', f'SCALE={scale}'] + ([f'ORDER={order}'] if order else [])
    return '\n'.join([f'LM={len(p)}'] + [f'{x:.4f} {y:.4f}' for x, y in p] + tail)


def read_tps(path):
    """One-specimen TPS -> (points in TPS coordinates, meta dict, coordinate lines)."""
    lines = Path(path).read_text().splitlines()
    k = int(lines[0].split('=')[1])
    coord = [ln.strip() for ln in lines[1:1 + k]]
    pts = np.array([[float(v) for v in ln.split()[:2]] for ln in coord], float)
    meta = {}
    for ln in lines[1 + k:]:
        if '=' in ln:
            a, b = ln.split('=', 1)
            meta[a.strip()] = b.strip()
    return pts, meta, coord


def to_img(pts_tps, img_h):
    p = np.asarray(pts_tps, float).copy()
    p[:, 1] = (img_h - 1) - p[:, 1]
    return p


def read_img_points(path, img_h):
    """TPS file -> points in IMAGE coordinates (file order)."""
    pts, meta, _ = read_tps(path)
    return to_img(pts, img_h), meta


def split68(pts):
    """68 points (internal first) -> (internal 6, outline 62)."""
    p = np.asarray(pts)
    if len(p) != N_INTERNAL + N_OUTLINE:
        raise ValueError(f'expected {N_INTERNAL + N_OUTLINE} points, got {len(p)}')
    return p[:N_INTERNAL], p[N_INTERNAL:]


def write_aggregate(out_file, files, sep='\n\n'):
    """Concatenate per-valve TPS files into one multi-specimen file."""
    blocks = [Path(f).read_text().strip() for f in files]
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    Path(out_file).write_text(sep.join(blocks) + ('\n' if blocks else ''))
    return len(blocks)


def clean_for_r(text, keep_scale=True, keep_image=True, keep_id=True, blank_line=True):
    """Remove our non-standard ORDER= line (and optionally SCALE/IMAGE/ID) from a
    single- or multi-specimen TPS text, for geomorph::readland.tps and tpsRelw."""
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        ln = lines[i].strip()
        if not ln.startswith('LM='):
            i += 1
            continue
        k = int(ln.split('=')[1])
        if blank_line and out:
            out.append('')
        out.append(f'LM={k}')
        out += [lines[i + j].strip() for j in range(1, k + 1)]
        j = i + 1 + k
        while j < len(lines) and not lines[j].strip().startswith('LM='):
            t = lines[j].strip()
            drop = (t == '' or t.startswith('ORDER=')
                    or (t.startswith('IMAGE=') and not keep_image)
                    or (t.startswith('ID=') and not keep_id)
                    or (t.startswith('SCALE=') and not keep_scale))
            if not drop:
                out.append(t)
            j += 1
        i = j
    return '\n'.join(out) + '\n'
