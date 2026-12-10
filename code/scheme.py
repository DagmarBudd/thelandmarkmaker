"""
scheme.py
=========
The 68-point landmark scheme (identical to phase 1) and the CW / CCW orders.

Point order in a 68-point file (ORDER=internal_first), 1-based:

    CW  :  1-6  HP, raphe_top, raphe_bot, DP, DL, HL
           7    apex_top
           8-37 R1..R30   right side, top -> bottom
           38   apex_bot
           39-68 L1..L30  left side, bottom -> top        (loop clockwise)
    CCW :  1-6  HL, raphe_top, raphe_bot, DL, DP, HP
           7    apex_top
           8-37 L1..L30   left side, top -> bottom
           38   apex_bot
           39-68 R1..R30  right side, bottom -> top       (loop counter-clockwise)

HP / HL = first stria top-right / top-left, DP / DL = bottom-right / bottom-left,
raphe_top / raphe_bot = proximal raphe ends at the central nodule.

CW and CCW are two click ORDERS = two independent digitisation replicates
(measurement error). The coordinates are the same kind; only the order differs.
`ccw_to_cw` turns a CCW file into CW order without touching any coordinate.

Outline-only files (62 points, steps 01 and 02) use the same outline orders
without the 6 internal points.
"""
from __future__ import annotations

import numpy as np

from lm_config import N_PER_SIDE, N_INTERNAL

INTERNAL_CW = ['HP', 'raphe_top', 'raphe_bot', 'DP', 'DL', 'HL']
INTERNAL_CCW = ['HL', 'raphe_top', 'raphe_bot', 'DL', 'DP', 'HP']
# position j in CW order takes the CCW point INT_PERM[j]; the permutation is its own inverse
INT_PERM = [INTERNAL_CCW.index(n) for n in INTERNAL_CW]      # [5, 1, 2, 4, 3, 0]

HINT = {'raphe_top': 'raphe top end (central nodule)', 'raphe_bot': 'raphe bottom end (central nodule)',
        'HP': 'first stria top-right', 'HL': 'first stria top-left',
        'DP': 'first stria bottom-right', 'DL': 'first stria bottom-left'}
COLOR_HEX = {'raphe_top': '#ffa000', 'raphe_bot': '#ff6f00', 'HP': '#1565c0', 'HL': '#1e88e5',
             'DP': '#0d47a1', 'DL': '#42a5f5'}
MIRROR = {'apex_top': 'apex_top', 'apex_bot': 'apex_bot', 'raphe_top': 'raphe_top',
          'raphe_bot': 'raphe_bot', 'HP': 'HL', 'HL': 'HP', 'DP': 'DL', 'DL': 'DP'}


def internal_order(orient):
    return list(INTERNAL_CW if str(orient).upper() == 'CW' else INTERNAL_CCW)


def outline_labels(n=N_PER_SIDE, orient='CW'):
    if str(orient).upper() == 'CW':
        return ['apex_top'] + [f'R{k + 1}' for k in range(n)] + ['apex_bot'] + [f'L{k + 1}' for k in range(n)]
    return ['apex_top'] + [f'L{k + 1}' for k in range(n)] + ['apex_bot'] + [f'R{k + 1}' for k in range(n)]


def labels68(orient='CW', n=N_PER_SIDE):
    return internal_order(orient) + outline_labels(n, orient)


def outline_perm(n=N_PER_SIDE):
    """CW outline <-> CCW outline: apex_top stays, the rest of the loop is reversed.
    The permutation is its own inverse."""
    K = 2 * n + 2
    return [(K - i) % K for i in range(K)]


def outline_cw_to_ccw(pts, n=N_PER_SIDE):
    return np.asarray(pts)[outline_perm(n)]


def ccw_to_cw(pts68, n=N_PER_SIDE):
    """68 points in CCW order (internal first) -> CW order. Coordinates unchanged."""
    p = np.asarray(pts68)
    inner = p[:N_INTERNAL][INT_PERM]
    outer = p[N_INTERNAL:N_INTERNAL + 2 * n + 2][outline_perm(n)]
    return np.vstack([inner, outer])


def ccw_to_cw_lines(lines68, n=N_PER_SIDE):
    """Same as ccw_to_cw on the text lines of a TPS block (keeps the exact digits)."""
    inner = [lines68[i] for i in INT_PERM]
    outer = lines68[N_INTERNAL:N_INTERNAL + 2 * n + 2]
    outer = [outer[i] for i in outline_perm(n)]
    return inner + outer


def outline_sliders(n=N_PER_SIDE, offset=0):
    """Sliding semilandmarks as one closed curve (before, slide, after), 1-based.
    The apices (1 and n+2 of the outline) are fixed."""
    K = 2 * n + 2
    apex = (1, n + 2)
    rows = []
    for i in range(1, K + 1):
        if i in apex:
            continue
        before = i - 1 if i > 1 else K
        after = i + 1 if i < K else 1
        rows.append((before + offset, i + offset, after + offset))
    return rows


def outline_pairs(n=N_PER_SIDE, offset=0):
    """Object-symmetry pairs R_k <-> L_(n+1-k) = (2+i, 2n+2-i), valid for CW and CCW."""
    return [(2 + i + offset, 2 * n + 2 - i + offset) for i in range(n)]


def internal_pairs(orient='CW'):
    names = internal_order(orient)
    idx = {nm: i + 1 for i, nm in enumerate(names)}
    return [(idx['HP'], idx['HL']), (idx['DP'], idx['DL'])]


def pairs68(orient='CW', n=N_PER_SIDE):
    return internal_pairs(orient) + outline_pairs(n, offset=N_INTERNAL)


def sliders68(n=N_PER_SIDE):
    return outline_sliders(n, offset=N_INTERNAL)


def scheme_dict(orient='CW', n=N_PER_SIDE):
    names = internal_order(orient)
    return {
        'total': N_INTERNAL + 2 * n + 2, 'internal': N_INTERNAL, 'outline': 2 * n + 2,
        'order': 'internal_first', 'orientation': str(orient).upper(),
        'internal_indices': [1, N_INTERNAL], 'outline_indices': [N_INTERNAL + 1, N_INTERNAL + 2 * n + 2],
        'internal_order': names,
        'outline_order': outline_labels(n, orient)[:1] + [outline_labels(n, orient)[1] + '..'
                                                          + outline_labels(n, orient)[n]]
                         + ['apex_bot'] + [outline_labels(n, orient)[n + 2] + '..' + outline_labels(n, orient)[-1]],
        'fixed_outline': [N_INTERNAL + 1, N_INTERNAL + n + 2],
        'apex_definition': 'intersection of the apical axis (PCA) with the outline, no symmetrisation',
        'pairs': 'internal HP<->HL, DP<->DL; outline R_k<->L_(n+1-k); apices and raphe on the midline',
        'points': {str(i + 1): f'{nm}: {HINT[nm]}' for i, nm in enumerate(names)},
    }


def help_svg(orient):
    """Small picture of the click order 1-6 for the annotator windows."""
    pos = {'HP': (150, 70), 'HL': (50, 70), 'DP': (150, 205), 'DL': (50, 205),
           'raphe_top': (100, 112), 'raphe_bot': (100, 162)}
    order = internal_order(orient)
    poly = ' '.join(f'{pos[nm][0]},{pos[nm][1]}' for nm in order)
    svg = ['<svg width="200" height="270" style="border:1px solid #eee;background:#fff">',
           '<ellipse cx="100" cy="137" rx="78" ry="125" fill="#fafafa" stroke="#ccc"/>',
           f'<polyline points="{poly}" fill="none" stroke="#e53935" stroke-width="2"/>']
    for i, nm in enumerate(order):
        x, y = pos[nm]
        svg.append(f'<circle cx="{x}" cy="{y}" r="8" fill="{COLOR_HEX[nm]}" stroke="#000" stroke-width="1.5"/>')
        svg.append(f'<text x="{x - 20}" y="{y + 5}" fill="#b71c1c" font-size="15" font-weight="bold">{i + 1}</text>')
    svg.append('</svg>')
    return ''.join(svg)
