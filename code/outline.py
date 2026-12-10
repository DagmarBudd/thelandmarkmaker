"""
outline.py
==========
Step 01 (and the geometry of step 02): valve mask -> outline -> 62 outline points.

Pipeline per crop (ported from phase 1 NB1_auto, method unchanged):
    mask: SAM (positive prompts on the valve axis) with a classical texture
          fallback -> Gaussian smoothing + hole filling
    outline: largest external contour, optional EFD smoothing (20 harmonics)
    points: apices = intersections of the apical (PCA) axis with the outline
            (on the symmetry axis, no symmetrisation of the mask), 2 x 30
            semilandmarks equally spaced by arc length on each side
    QC: solidity, aspect, area fraction, EFD deviation and - new in this project -
        the distance of the automatic apices from the apex clicks of the crop
        project (selection.csv, crop pixel coordinates).

New: when selection.csv carries the apex clicks (apex_top_cx/cy, apex_bot_cx/cy),
the SAM positive prompts are placed on the line between them instead of a fixed
vertical line, and `apex_dev_px` is reported; above APEX_TOL_PX the valve goes to
'review'.
"""
from __future__ import annotations

import csv
import warnings
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import manifest as M
import scheme as S
import tps_io as T
from lm_config import N_PER_SIDE

warnings.filterwarnings('ignore')

APEX_TOL_PX = 15.0


# ----------------------------------------------------------------------------
# small image helpers
# ----------------------------------------------------------------------------
def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _texture_otsu(gray, k):
    """Local standard deviation -> Otsu. Striae and raphe = high local std."""
    g = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    mean = cv2.blur(g, (k, k))
    std = np.sqrt(np.clip(cv2.blur(g * g, (k, k)) - mean * mean, 0, None))
    s8 = cv2.normalize(std, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, tex = cv2.threshold(s8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return tex


def _keep_largest_cc(mask):
    n, lbl = cv2.connectedComponents(mask.astype(np.uint8))
    if n <= 2:
        return mask.astype(np.uint8)
    areas = [(lbl == i).sum() for i in range(1, n)]
    return (lbl == 1 + int(np.argmax(areas))).astype(np.uint8)


def smooth_fill(mask, sigma):
    sm = ndi.gaussian_filter(mask.astype(np.float32), sigma) > 0.5
    return ndi.binary_fill_holes(sm).astype(np.uint8)


def enhance_image(gray, clip=2.0, tile=8, sharp=1.0):
    """CLAHE + unsharp mask (only for viewing or as optional SAM input)."""
    out = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile))).apply(gray) \
        if clip and clip > 0 else gray.copy()
    if sharp and sharp > 0:
        blur = cv2.GaussianBlur(out, (0, 0), 2.0)
        out = cv2.addWeighted(out, 1.0 + 0.6 * sharp, blur, -0.6 * sharp, 0)
    return out


# ----------------------------------------------------------------------------
# SAM
# ----------------------------------------------------------------------------
_SAM = {}
_SAM_ERR = None


def get_sam(model_path):
    if model_path not in _SAM:
        from ultralytics import SAM
        _SAM[model_path] = SAM(str(model_path))
    return _SAM[model_path]


def _prompt_points(H, W, prior=None, fracs=(0.30, 0.50, 0.70)):
    """Positive prompts: on the line between the apex clicks when known,
    otherwise on the vertical centre line of the crop."""
    if prior is not None:
        (tx, ty), (bx, by) = prior
        return [[int(round(tx + f * (bx - tx))), int(round(ty + f * (by - ty)))] for f in fracs]
    return [[W // 2, int(H * f)] for f in fracs]


def sam_mask(gray, model_path, prior=None):
    H, W = gray.shape
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    pos = _prompt_points(H, W, prior)
    r = get_sam(model_path)(rgb, points=pos, labels=[1] * len(pos), verbose=False)
    if r[0].masks is None:
        return None
    masks = r[0].masks.data.cpu().numpy()
    cx, cy = pos[len(pos) // 2]

    def fix(m):
        m = m > 0.5
        if m.shape != (H, W):
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        return m

    best, bestsc = None, -1
    for m in masks:
        m = fix(m)
        a = m.sum()
        if a < 0.01 * H * W or a > 0.85 * H * W:
            continue
        hit = m[min(max(cy, 0), H - 1), min(max(cx, 0), W - 1)]
        sc = (1e9 if hit else 0) - a          # must cover the centre, then the smallest
        if sc > bestsc:
            bestsc, best = sc, m
    if best is None:
        return None
    return _keep_largest_cc(ndi.binary_fill_holes(best).astype(np.uint8))


# ----------------------------------------------------------------------------
# classical fallback
# ----------------------------------------------------------------------------
def _central(binary, cx, H, W, band=0.5):
    n, lbl, st, ce = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    if n <= 1:
        return None
    bsl = slice(int(cx - band * W / 2), int(cx + band * W / 2))
    best, score = -1, -1
    for i in range(1, n):
        comp = lbl == i
        a = st[i, cv2.CC_STAT_AREA]
        if a < 0.008 * H * W:
            continue
        cov = comp[:, bsl].sum() / comp.sum()
        vert = st[i, cv2.CC_STAT_HEIGHT] / (st[i, cv2.CC_STAT_WIDTH] + 1e-6)
        sc = cov * np.sqrt(a) * np.clip(vert, 0.5, 6) * (1 - abs(ce[i][0] - cx) / W)
        if sc > score:
            score, best = sc, i
    return (lbl == best) if best > 0 else None


def classical_mask(gray, k_tex=9, close_k=15, open_r=14, band=0.5):
    H, W = gray.shape
    tex = _texture_otsu(gray, k_tex)
    tex = cv2.morphologyEx(tex, cv2.MORPH_CLOSE, _disk(close_k // 2))
    tex = ndi.binary_fill_holes(tex > 0).astype(np.uint8)
    op = cv2.morphologyEx(tex, cv2.MORPH_OPEN, _disk(open_r))
    comp = _central(op, W // 2, H, W, band)
    if comp is None or comp.sum() < 0.01 * H * W:
        return None
    return comp.astype(np.uint8)


def segment(gray, method='auto', sam_model='sam_l.pt', prior=None, smooth_sigma=3.0):
    """-> (mask 0/1, method used). 'auto'/'sam' try SAM and fall back to 'classical'."""
    global _SAM_ERR
    m, used = None, None
    if method in ('sam', 'auto'):
        try:
            mm = sam_mask(gray, sam_model, prior)
            if mm is not None and mm.sum() > 0:
                m, used = mm, 'sam'
        except Exception as e:
            if _SAM_ERR is None:
                _SAM_ERR = repr(e)
                print('SAM failed -> classical fallback. First error:', _SAM_ERR)
    if m is None:
        cm = classical_mask(gray)
        if cm is not None:
            m, used = cm, 'classical'
    if m is None:
        return None, None
    return smooth_fill(m, smooth_sigma), used


# ----------------------------------------------------------------------------
# EFD smoothing
# ----------------------------------------------------------------------------
def efd_coeffs(contour, harmonics):
    xy = contour.astype(np.float64)
    dxy = np.diff(np.vstack([xy, xy[0]]), axis=0)
    dt = np.sqrt((dxy ** 2).sum(1))
    dt[dt == 0] = 1e-9
    t = np.concatenate([[0], np.cumsum(dt)])
    T_ = t[-1]
    phi = 2 * np.pi * t / T_
    C = np.zeros((harmonics, 4))
    for nn in range(1, harmonics + 1):
        k = T_ / (2 * nn * nn * np.pi * np.pi)
        cd = np.cos(nn * phi[1:]) - np.cos(nn * phi[:-1])
        sd = np.sin(nn * phi[1:]) - np.sin(nn * phi[:-1])
        C[nn - 1] = [k * np.sum(dxy[:, 0] / dt * cd), k * np.sum(dxy[:, 0] / dt * sd),
                     k * np.sum(dxy[:, 1] / dt * cd), k * np.sum(dxy[:, 1] / dt * sd)]
    return C, (xy[:, 0].mean(), xy[:, 1].mean())


def efd_curve(contour, harmonics=20, n_out=1200):
    if len(contour) < 8:
        return contour
    C, cen = efd_coeffs(contour, harmonics)
    t = np.linspace(0, 2 * np.pi, n_out, endpoint=False)
    x = np.zeros(n_out)
    y = np.zeros(n_out)
    for nn in range(1, harmonics + 1):
        a, b, c, d = C[nn - 1]
        x += a * np.cos(nn * t) + b * np.sin(nn * t)
        y += c * np.cos(nn * t) + d * np.sin(nn * t)
    x += cen[0] - x.mean()
    y += cen[1] - y.mean()
    return np.column_stack([x, y])


def _max_dev(a, b):
    return float(cKDTree(b).query(a)[0].max())


# ----------------------------------------------------------------------------
# apical axis, apices, 62 outline points
# ----------------------------------------------------------------------------
def _axis(c):
    cen = c.mean(0)
    _, _, vt = np.linalg.svd(c - cen, full_matrices=False)
    d = vt[0] / (np.linalg.norm(vt[0]) + 1e-12)
    return cen, d


def _apices_extremal(c):
    cen = c.mean(0)
    i1 = int(np.argmax(((c - cen) ** 2).sum(1)))
    i2 = int(np.argmax(((c - c[i1]) ** 2).sum(1)))
    return i1, i2


def _two_sides(c):
    """Split the closed outline at the two intersections with the apical axis.
    -> (apex_top, apex_bot, side R, side L), both sides oriented top -> bottom,
    or None when the axis crosses the outline fewer than 2 times."""
    cen, d = _axis(c)
    nrm = np.array([-d[1], d[0]])
    N = len(c)
    f = (c - cen) @ nrm
    seq, cross = [], []
    for i in range(N):
        seq.append(c[i])
        j = (i + 1) % N
        fi, fj = f[i], f[j]
        if (fi < 0) != (fj < 0) and (fi - fj) != 0:
            a = fi / (fi - fj)
            P = c[i] + a * (c[j] - c[i])
            seq.append(P)
            cross.append((len(seq) - 1, P, float((P - cen) @ d)))
    if len(cross) < 2:
        return None
    cs = sorted(cross, key=lambda r: r[2])
    bpos, Pbot = cs[0][0], cs[0][1]
    tpos, Ptop = cs[-1][0], cs[-1][1]
    Mlen = len(seq)

    def walk(a, b):
        out, k = [], a
        while True:
            out.append(seq[k])
            if k == b:
                break
            k = (k + 1) % Mlen
        return np.asarray(out, float)

    arc1 = walk(tpos, bpos)
    arc2 = walk(bpos, tpos)[::-1]

    def mperp(a):
        return float(((a[1:-1] - cen) @ nrm).mean()) if len(a) > 2 else 0.0

    sideR, sideL = (arc1, arc2) if mperp(arc1) >= mperp(arc2) else (arc2, arc1)
    return np.asarray(Ptop, float), np.asarray(Pbot, float), sideR, sideL


def _resample(arc, n):
    seg = np.sqrt((np.diff(arc, axis=0) ** 2).sum(1))
    t = np.concatenate([[0], np.cumsum(seg)])
    tt = np.linspace(0, t[-1], n + 2)[1:-1]
    return np.column_stack([np.interp(tt, t, arc[:, 0]), np.interp(tt, t, arc[:, 1])])


def outline_landmarks(c, n=N_PER_SIDE, orient='CW'):
    """Outline -> 2 + 2n points as one continuous loop, CW (default) or CCW."""
    res = _two_sides(c)
    if res is None:
        i1, i2 = _apices_extremal(c)
        lo, hi = sorted([i1, i2])
        A = c[lo:hi + 1]
        B = np.vstack([c[hi:], c[:lo + 1]])
        if c[lo][1] > c[hi][1]:
            A, B = A[::-1], B[::-1]
            Ptop, Pbot = c[hi], c[lo]
        else:
            Ptop, Pbot = c[lo], c[hi]
        if A[:, 0].mean() < B[:, 0].mean():
            A, B = B, A
        sideR, sideL = A, B
    else:
        Ptop, Pbot, sideR, sideL = res
        if Ptop[1] > Pbot[1]:                       # apex_top = higher in the image
            Ptop, Pbot = Pbot, Ptop
            sideR, sideL = sideR[::-1], sideL[::-1]
        if sideR[:, 0].mean() < sideL[:, 0].mean():  # R = right side (larger x)
            sideR, sideL = sideL, sideR
    R = _resample(sideR, n)
    L = _resample(sideL, n)
    if str(orient).upper() == 'CW':
        pts = np.vstack([Ptop, R, Pbot, L[::-1]])
    else:
        pts = np.vstack([Ptop, L, Pbot, R[::-1]])
    return pts, S.outline_labels(n, orient)


def quality(c, H, W):
    area = cv2.contourArea(c.astype(np.float32))
    hull = cv2.convexHull(c.astype(np.float32))
    sol = area / (cv2.contourArea(hull) + 1e-6)
    x, y, w, h = cv2.boundingRect(c.astype(np.int32))
    return dict(solidity=round(sol, 3), aspect=round(h / (w + 1e-6), 2), area_frac=round(area / (H * W), 3))


def qc_flags(q, sol_min=0.90, asp_lo=1.8, asp_hi=13.0, af_lo=0.02, af_hi=0.6):
    flags = []
    if q['solidity'] < sol_min:
        flags.append('solidity')
    if not (asp_lo < q['aspect'] < asp_hi):
        flags.append('aspect')
    if not (af_lo < q['area_frac'] < af_hi):
        flags.append('area')
    return flags


def apex_dev(pts, prior):
    """Largest distance (px) of the automatic apices from the clicked ones."""
    if prior is None:
        return None
    n = (len(pts) - 2) // 2
    top, bot = np.asarray(pts[0]), np.asarray(pts[n + 1])
    return round(max(float(np.hypot(*(top - prior[0]))), float(np.hypot(*(bot - prior[1])))), 1)


def contour_to_result(c, H, W, n=N_PER_SIDE, use_efd=True, harmonics=20, prior=None, apex_tol=APEX_TOL_PX):
    """Outline (dense) -> dict with 62 points, QC and status."""
    c_raw = c.copy()
    efd_dev = efd_dev2 = float('nan')
    if use_efd:
        try:
            c = efd_curve(c, harmonics)
            efd_dev = _max_dev(c_raw, c)
            efd_dev2 = _max_dev(c_raw, efd_curve(c_raw, 2 * harmonics))
        except Exception:
            pass
    pts, labels = outline_landmarks(c, n, 'CW')
    q = quality(c, H, W)
    flags = qc_flags(q)
    ad = apex_dev(pts, prior)
    if ad is not None and ad > apex_tol:
        flags.append('apex')
    return dict(pts=pts, labels=labels, contour=c, status='review' if flags else 'ok',
                flags=','.join(flags) or 'OK', apex_dev_px=ad if ad is not None else '',
                efd_maxdev=round(efd_dev, 2), efd_maxdev_2x=round(efd_dev2, 2), **q)


def mask_to_result(mask, H, W, n=N_PER_SIDE, use_efd=True, harmonics=20, prior=None):
    """Mask -> result (used by step 02 after a manual cut / add; no symmetrisation)."""
    if mask is None or mask.sum() == 0:
        return None
    sm = smooth_fill(mask, 3)
    cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    if len(c) < 20:
        return None
    return contour_to_result(c, H, W, n, use_efd, harmonics, prior)


def process_image(gray, n=N_PER_SIDE, method='auto', sam_model='sam_l.pt', use_efd=True, harmonics=20,
                  prior=None, presam=False, enh=(2.0, 8, 1.0)):
    H, W = gray.shape
    seg_in = enhance_image(gray, *enh) if presam else gray
    sm, used = segment(seg_in, method, sam_model, prior)
    if sm is None:
        return None
    res = mask_to_result(sm, H, W, n, use_efd, harmonics, prior)
    if res is not None:
        res['method'] = used
    return res


def apply_cut(mask, pts, keep_pt=None, thick=4):
    """Cut the mask along a polyline and keep the part with keep_pt (default centre)."""
    m = mask.copy()
    if len(pts) < 2:
        return mask
    cv2.polylines(m, [np.array(pts, np.int32)], False, 0, thick)
    n, lbl = cv2.connectedComponents(m)
    if n <= 1:
        return mask
    if keep_pt is None:
        keep_pt = (m.shape[1] // 2, m.shape[0] // 2)
    kc = lbl[min(max(keep_pt[1], 0), m.shape[0] - 1), min(max(keep_pt[0], 0), m.shape[1] - 1)]
    if kc == 0:
        kc = 1 + int(np.argmax([(lbl == i).sum() for i in range(1, n)]))
    return ndi.binary_fill_holes(lbl == kc).astype(np.uint8)


def apply_add(mask, pts):
    m = mask.copy()
    if len(pts) >= 3:
        cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    return ndi.binary_fill_holes(m).astype(np.uint8)


def mask_from_points(pts, H, W):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.asarray(pts).astype(np.int32)], 1)
    return m


# ----------------------------------------------------------------------------
# drawing + saving
# ----------------------------------------------------------------------------
def background(variant, gray, color=None, enh=(2.0, 8, 1.0)):
    if variant == 'original':
        return color.copy() if color is not None else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if variant == 'grayscale':
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if variant == 'enhance':
        return cv2.cvtColor(enhance_image(gray, *enh), cv2.COLOR_GRAY2BGR)
    return None


def draw_outline(bg, res, n=N_PER_SIDE, prior=None, r=4):
    over = bg.copy()
    if res is None:
        return over
    pts = res['pts']
    cv2.drawContours(over, [np.asarray(res['contour']).astype(np.int32)], -1, (255, 80, 0), 2)
    for (x, y) in pts[1:n + 1]:
        cv2.circle(over, (int(x), int(y)), r, (0, 128, 255), -1)      # right side
    for (x, y) in pts[n + 2:2 * n + 2]:
        cv2.circle(over, (int(x), int(y)), r, (0, 220, 0), -1)        # left side
    cv2.drawMarker(over, tuple(np.int32(pts[0])), (0, 0, 255), cv2.MARKER_TRIANGLE_UP, 18, 3)
    cv2.drawMarker(over, tuple(np.int32(pts[n + 1])), (0, 0, 255), cv2.MARKER_TRIANGLE_DOWN, 18, 3)
    if prior is not None:                                              # apex clicks from the crop project
        for p in prior:
            cv2.drawMarker(over, (int(p[0]), int(p[1])), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
    return over


def save_outline(out_dir, locality, image_name, sid, gray, res, color=None, variants=('original',),
                 enh=(2.0, 8, 1.0), prior=None, n=N_PER_SIDE):
    """Write <out>/<locality>/<stem>.tps (62 points, CW), _landmarks.csv,
    _contour.csv (dense outline) and overlays img_<variant>/<stem>_overlay.png."""
    H, W = gray.shape
    sub = Path(out_dir) / locality
    sub.mkdir(parents=True, exist_ok=True)
    stem = Path(image_name).stem
    (sub / f'{stem}.tps').write_text(T.tps_block(res['pts'], H, image_name, sid) + '\n')
    np.savetxt(sub / f'{stem}_contour.csv', np.asarray(res['contour']), delimiter=',', header='x,y',
               comments='', fmt='%.3f')
    with open(sub / f'{stem}_landmarks.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['point', 'label', 'x_img', 'y_img'])
        for i, (lb, (x, y)) in enumerate(zip(res['labels'], res['pts']), 1):
            w.writerow([i, lb, f'{x:.3f}', f'{y:.3f}'])
    for v in variants:
        bg = background(v, gray, color, enh)
        if bg is None:
            continue
        od = sub / f'img_{v}'
        od.mkdir(exist_ok=True)
        cv2.imwrite(str(od / f'{stem}_overlay.png'), draw_outline(bg, res, n, prior))


def prior_from_selection(row):
    """Apex clicks of the crop project in crop pixels -> ((tx,ty),(bx,by)) or None."""
    try:
        return ((float(row['apex_top_cx']), float(row['apex_top_cy'])),
                (float(row['apex_bot_cx']), float(row['apex_bot_cy'])))
    except (KeyError, TypeError, ValueError):
        return None


MANIFEST_COLS = ['id', 'locality', 'name', 'status', 'method', 'flags', 'apex_dev_px', 'solidity', 'aspect',
                 'area_frac', 'efd_maxdev_px', 'efd_maxdev_2x_px', 'deformed', 'params']


def params_key(method, sam_model, use_efd, harmonics, use_prior, presam, enh, n):
    """Short hash of the step-01 parameters, stored with every row: an incremental run
    never mixes outlines made with different settings."""
    import hashlib
    txt = repr((method, Path(str(sam_model)).name, bool(use_efd), int(harmonics), bool(use_prior), bool(presam),
                tuple(enh), int(n)))
    return hashlib.sha1(txt.encode()).hexdigest()[:10]


def run_auto(paths, method='auto', sam_model='sam_l.pt', use_efd=True, harmonics=20, use_prior=True,
             presam=False, enh=(2.0, 8, 1.0), variants=('original',), incremental=True, n=N_PER_SIDE):
    """Step 01 over the whole input set -> paths.outline_auto."""
    out = Path(paths.outline_auto)
    out.mkdir(parents=True, exist_ok=True)
    sel = M.selection_by_sid(paths.input)
    old = {r['id']: r for r in M.read_csv(out / 'manifest.csv')} if incremental else {}
    pkey = params_key(method, sam_model, use_efd, harmonics, use_prior, presam, enh, n)
    other = sorted({r.get('params', '') for r in old.values()} - {pkey})
    if other:
        raise RuntimeError(f'01 was run before with other parameters ({other}); an incremental run would mix '
                           'the outlines. Set INCREMENTAL = False to redo every valve with the current settings '
                           '(02 must then be checked again).')
    rows, n_skip = [], 0
    try:
        from tqdm.auto import tqdm
    except Exception:
        def tqdm(it, **k):
            return it
    images = M.list_images(paths.input)
    print(f'{len(images)} crops in {paths.input}')
    for p in tqdm(images, desc='01 outline', unit='crop'):
        loc, name = p.parent.name, p.name
        sid = M.sid_of(loc, name)
        srow = sel.get(sid, {})
        if incremental and sid in old and (out / loc / f'{p.stem}.tps').exists():
            rows.append(old[sid])
            n_skip += 1
            continue
        color = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if color is None:
            rows.append({'id': sid, 'locality': loc, 'name': name, 'status': 'fail', 'flags': 'unreadable',
                         'params': pkey})
            continue
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        prior = prior_from_selection(srow) if use_prior else None
        res = process_image(gray, n, method, sam_model, use_efd, harmonics, prior, presam, enh)
        if res is None:
            rows.append({'id': sid, 'locality': loc, 'name': name, 'status': 'fail', 'flags': 'no_mask',
                         'params': pkey})
            continue
        save_outline(out, loc, name, sid, gray, res, color, variants, enh, prior, n)
        rows.append({'id': sid, 'locality': loc, 'name': name, 'status': res['status'], 'method': res['method'],
                     'flags': res['flags'], 'apex_dev_px': res['apex_dev_px'], 'solidity': res['solidity'],
                     'aspect': res['aspect'], 'area_frac': res['area_frac'], 'efd_maxdev_px': res['efd_maxdev'],
                     'efd_maxdev_2x_px': res['efd_maxdev_2x'], 'deformed': srow.get('deformed', ''),
                     'params': pkey})
    M.write_csv(out / 'manifest.csv', rows, MANIFEST_COLS)
    T.write_aggregate(out / 'all_valves.tps', sorted(t for t in out.rglob('*.tps') if t.name != 'all_valves.tps'))
    with open(out / 'sliders.csv', 'w', newline='') as f:
        csv.writer(f).writerows([('before', 'slide', 'after')] + S.outline_sliders(n))
    with open(out / 'pairs.csv', 'w', newline='') as f:
        csv.writer(f).writerows([('right', 'left')] + S.outline_pairs(n))
    cc = Counter(r['status'] for r in rows)
    print(f'done: {dict(cc)} of {len(images)}' + (f' | kept from earlier run: {n_skip}' if n_skip else ''))
    ad = [float(r['apex_dev_px']) for r in rows if str(r.get('apex_dev_px', '')) not in ('', 'nan')]
    if ad:
        print(f'apex deviation from the crop-project clicks: median {np.median(ad):.1f} px, '
              f'max {max(ad):.1f} px, over {APEX_TOL_PX:.0f} px: {sum(a > APEX_TOL_PX for a in ad)}')
    return rows
