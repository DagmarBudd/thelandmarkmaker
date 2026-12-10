"""
win_common.py
=============
Shared pieces of the three Colab windows (02 outline, 03 internal, 04 Fixator):
image loading with a local prefetch and a small cache, PNG -> base64, the list of
exclusion reasons, registration of the Colab callbacks and small JS snippets.

Every window backend keeps its logic in plain methods (`_do_*`) that return dicts,
so it can be tested without Colab. The Colab callbacks only wrap them in JSON.
"""
from __future__ import annotations

import base64
import shutil
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from lm_config import IMG_EXT

EXCLUDE_REASONS = ['bad_outline_not_fixable', 'blurred', 'overlap_debris', 'broken', 'structures_not_visible',
                   'other']
BG_MODES = ('original', 'grayscale', 'enhance')


def png_b64(bgr):
    ok, buf = cv2.imencode('.png', bgr)
    return 'data:image/png;base64,' + base64.b64encode(buf.tobytes()).decode()


def hex2bgr(h):
    h = h.lstrip('#')
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def prefetch(src, dst='/content/_lm_input'):
    """Copy the input set once to the local Colab disk (fast switching between crops)."""
    src, dst = Path(src), Path(dst)
    n = 0
    for f in src.rglob('*'):
        if f.is_file() and f.suffix.lower() in IMG_EXT:
            out = dst / f.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists() or f.stat().st_size != out.stat().st_size:
                shutil.copy2(f, out)
                n += 1
    print(f'prefetch: {n} images copied to the local disk ({dst})')
    return dst


class ImageCache:
    """Reads <input>/<locality>/<name> once (colour + gray) and keeps the last N."""

    def __init__(self, input_dir, size=24):
        self.dir = Path(input_dir)
        self.size = size
        self._c = OrderedDict()

    def get(self, locality, name):
        key = (locality, name)
        if key in self._c:
            self._c.move_to_end(key)
            return self._c[key]
        p = self.dir / locality / name
        color = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if color is None:
            raise FileNotFoundError(f'image not readable: {p}')
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        self._c[key] = (color, gray)
        if len(self._c) > self.size:
            self._c.popitem(last=False)
        return color, gray


def json_out(d):
    from IPython.display import JSON
    return JSON(d)


def register(prefix, mapping):
    """Register Colab callbacks '<prefix>_<name>' -> function returning a dict."""
    from google.colab import output
    for name, fn in mapping.items():
        output.register_callback(f'{prefix}_{name}', (lambda f: (lambda *a: json_out(f(*a))))(fn))


def reasons_options():
    return '<option value="">-- reason --</option>' + ''.join(
        f'<option value="{r}">{r}</option>' for r in EXCLUDE_REASONS)


def bg_options():
    return ''.join(f'<option value="{b}">{b}</option>' for b in BG_MODES)


# JS: call a Python callback and fill the locality select. %P% = callback prefix.
JS_COMMON = r"""
  function call(n,a){return google.colab.kernel.invokeFunction('%P%_'+n,a||[],{}).then(r=>r.data['application/json']);}
  function fillLoc(sel,d){ if(!d.localities) return;
    if(sel.options.length!==d.localities.length+1){
      sel.innerHTML='<option value="all">all localities</option>'+d.localities.map(l=>'<option value="'+l+'">'+l+'</option>').join('');}
    if(d.loc_filter) sel.value=d.loc_filter; }
"""


def js_common(prefix):
    return JS_COMMON.replace('%P%', prefix)


def stats_table(rows, key_status, done_states, title):
    """Print counts per locality: total / done / excluded / remaining."""
    from collections import Counter, defaultdict
    by = defaultdict(Counter)
    for r in rows:
        st = r.get(key_status, '')
        by[r['locality']]['total'] += 1
        by[r['locality']]['excluded' if st == 'excluded' else ('done' if st in done_states else 'left')] += 1
    tot = Counter()
    print(title)
    for loc in sorted(by):
        c = by[loc]
        tot.update(c)
        print(f"  {loc:32} | total {c['total']:3} | done {c['done']:3} | excluded {c['excluded']:3} | left {c['left']:3}")
    print(f"  {'-- ALL --':32} | total {tot['total']:3} | done {tot['done']:3} | excluded {tot['excluded']:3} "
          f"| left {tot['left']:3}")
    return tot


def as_float_pts(pts):
    return np.asarray([[float(a), float(b)] for a, b in pts], float)
