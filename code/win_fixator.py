"""
win_fixator.py
==============
Step 04: Fixator - compares the CW and CCW clicks of every internal point and lets
you fix GROSS errors (wrong structure clicked). The fix panel opens with the current
6 points of the chosen orientation; drag only the wrong point, the others stay as
they are (Clear starts an empty re-click if really needed).

Input : 03_internal_cw/ and 03_internal_ccw/ (raw replicates, never changed here)
Output: 04_verified_<cw|ccw>/<loc>/<stem>.tps (68 points, same order as in 03),
        manifest_verified.csv, all_valves.tps, pairs.csv, sliders.csv, scheme.json,
        _main/fixator_log.csv (every saved point: old, new, shift, class)

Zones by the CW-CCW distance of a point: green <= ZONE_GREEN px, orange <= ZONE_ORANGE px,
red above. Rule: fix only gross errors. The measurement error is computed in step 05
from the RAW files of step 03, so polishing small differences here does not make
the error smaller; it only makes the verified data less honest. The log marks every
point of a save as 'unchanged' or 'fixed' (with its shift in px), so this can be
checked afterwards (sanity check: one save moving 3+ points = a full re-click).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import blind as B
import checks as CK
import manifest as M
import outline as O
import scheme as S
import tps_io as T
import win_common as WC
import win_internal as WI
from lm_config import N_INTERNAL, N_PER_SIDE, N_TOTAL

LABS = ['HP', 'HL', 'DP', 'DL', 'raphe_top', 'raphe_bot']
COLS = ['id', 'locality', 'name', 'orient', 'status', 'max_dev', 'zone', 'changed_points']


class FixatorBackend:
    def __init__(self, paths, zone_green=6.0, zone_orange=15.0, show='pending', bg_mode='original',
                 prefetch_local=False, n=N_PER_SIDE, blind=True):
        self.Pa = paths
        self.blind = bool(blind)
        self.codes = B.codes(paths) if self.blind else {}
        self.RAW = {o: Path(paths.internal(o)) for o in ('CW', 'CCW')}
        self.VER = {o: Path(paths.verified(o)) for o in ('CW', 'CCW')}
        for o in ('CW', 'CCW'):
            WI.write_globals(self.VER[o], o, n)
        self.n = n
        self.zg, self.zo = float(zone_green), float(zone_orange)
        self.show = show
        self.bg = bg_mode
        self.cmp_src = 'raw'
        self.zone_filter = 'all'
        self.loc_filter = 'all'
        img_dir = WC.prefetch(paths.input) if prefetch_local else paths.input
        self.imgs = WC.ImageCache(img_dir)
        self.sel = M.selection_by_sid(paths.input)
        self._rows = self._list()
        self._localities = sorted({r['locality'] for r in self._rows})
        self._reload()

    # ---------------- files ----------------
    def _f(self, base, r):
        return base / r['locality'] / f"{Path(r['name']).stem}.tps"

    def _list(self):
        excl = M.excluded(self.Pa)
        by = {}
        for o in ('CW', 'CCW'):
            for r in M.read_csv(self.RAW[o] / 'manifest_internal.csv'):
                if r['status'] != 'done':
                    continue
                d = by.setdefault(r['id'], {'id': r['id'], 'locality': r['locality'], 'name': r['name'],
                                            'cw': False, 'ccw': False, '_zone': None})
                d[o.lower()] = self._f(self.RAW[o], r).exists()
        rows = []
        for d in by.values():
            d['excluded'] = d['id'] in excl
            d['deformed'] = self.sel.get(d['id'], {}).get('deformed', '')
            rows.append(d)
        return B.sort_rows(rows, self.Pa, '04_fixator', self.blind)

    def _verified(self):
        v = {}
        for o in ('CW', 'CCW'):
            for d in M.read_csv(self.VER[o] / 'manifest_verified.csv'):
                if d.get('status') == 'verified':
                    v.setdefault(d['id'], set()).add(o)
        return v

    def _needed(self, r):
        return {o for o in ('CW', 'CCW') if r[o.lower()]}

    def _is_done(self, r, ver):
        need = self._needed(r)
        return bool(need) and need <= ver.get(r['id'], set())

    def _read(self, orient, r, H, source='raw'):
        """-> (internal points by label, outline 62) in image coordinates, or (None, None)."""
        f = self._f(self.VER[orient], r) if source == 'verified' else None
        if f is None or not f.exists():
            f = self._f(self.RAW[orient], r)
        if not f.exists():
            return None, None
        pts, meta = T.read_img_points(f, H)
        if len(pts) != N_TOTAL or meta.get('ORDER') != 'internal_first':
            raise ValueError(f'{f}: expected {N_TOTAL} points with ORDER=internal_first')
        names = S.internal_order(orient)
        return {names[j]: pts[j] for j in range(N_INTERNAL)}, pts[N_INTERNAL:]

    def zone(self, d):
        return 'green' if d <= self.zg else ('orange' if d <= self.zo else 'red')

    def errors(self, cw, ccw):
        if not cw or not ccw:
            return None
        out = {}
        for lab in LABS:
            d = float(np.hypot(*(np.asarray(cw[lab]) - np.asarray(ccw[lab]))))
            out[lab] = {'dist': round(d, 1), 'zone': self.zone(d)}
        return out

    def _valve_zone(self, r):
        if r['_zone'] is None:
            if not (r['cw'] and r['ccw']):
                r['_zone'] = 'none'
            else:
                H = self.imgs.get(r['locality'], r['name'])[1].shape[0]
                e = self.errors(self._read('CW', r, H)[0], self._read('CCW', r, H)[0])
                r['_zone'] = self.zone(max(v['dist'] for v in e.values()))
        return r['_zone']

    # ---------------- filters ----------------
    def _keep(self, r, ver):
        if r['excluded']:
            return self.show in ('all', 'excluded')
        if self.show == 'excluded':
            return False
        done = self._is_done(r, ver)
        if self.show == 'pending' and done:
            return False
        if self.show == 'verified' and not done:
            return False
        if self.zone_filter != 'all' and self._valve_zone(r) != self.zone_filter:
            return False
        return True

    def _reload(self):
        ver = self._verified()
        self.items = [r for r in self._rows if self._keep(r, ver)
                      and (self.loc_filter == 'all' or r['locality'] == self.loc_filter)]
        self.i = 0

    # ---------------- payload ----------------
    def _empty(self, msg):
        return {'empty': True, 'msg': msg, 'show': self.show, 'zone_filter': self.zone_filter, 'bg': self.bg,
                'localities': [] if self.blind else self._localities, 'loc_filter': self.loc_filter}

    def _do_load(self, i):
        if not self.items:
            return self._empty('no valves in this filter')
        self.i = max(0, min(int(i), len(self.items) - 1))
        r = self.items[self.i]
        color, g = self.imgs.get(r['locality'], r['name'])
        H, W = g.shape
        src = 'verified' if self.cmp_src == 'verified' else 'raw'
        cw, ol_cw = self._read('CW', r, H, src) if r['cw'] else (None, None)
        ccw, ol_ccw = self._read('CCW', r, H, src) if r['ccw'] else (None, None)
        outline = ol_cw if ol_cw is not None else ol_ccw
        err = self.errors(cw, ccw)
        maxd = max((v['dist'] for v in err.values()), default=None) if err else None
        ver = self._verified()
        tolist = lambda d: {k: [float(v[0]), float(v[1])] for k, v in d.items()} if d else None
        # current points (verified if it exists, else raw) to pre-fill the fix panel
        cur = {}
        for o in ('CW', 'CCW'):
            if r[o.lower()]:
                c = self._read(o, r, H, 'verified')[0]
                cur[o] = [[float(c[l][0]), float(c[l][1])] for l in S.internal_order(o)]
        bg = O.background(self.bg, g, color)
        d = {'sid': r['id'], 'locality': r['locality'], 'name': r['name'], 'deformed': r['deformed'],
                'idx': self.i + 1, 'total': len(self.items), 'png': WC.png_b64(bg), 'W': int(W), 'H': int(H),
                'outline': outline.tolist() if outline is not None else None,
                'cw': tolist(cw), 'ccw': tolist(ccw), 'cur': cur, 'errors': err, 'maxdev': maxd,
                'zone': self.zone(maxd) if maxd is not None else None,
                'missing': None if (r['cw'] and r['ccw']) else ('CCW missing' if r['cw'] else 'CW missing'),
                'excluded': r['excluded'], 'ver_orients': sorted(ver.get(r['id'], set())),
                'order_cw': S.internal_order('CW'), 'order_ccw': S.internal_order('CCW'),
                'help_cw': S.help_svg('CW'), 'help_ccw': S.help_svg('CCW'), 'col': S.COLOR_HEX,
                'bg': self.bg, 'cmp_src': self.cmp_src, 'show': self.show, 'zone_filter': self.zone_filter,
                'localities': self._localities, 'loc_filter': self.loc_filter, 'zg': self.zg, 'zo': self.zo}
        return B.mask_payload(d, self.codes.get(r['id'], '?')) if self.blind else d

    # ---------------- save ----------------
    def save(self, orient, new_internal):
        """Write the verified 68-point file of one orientation (outline from 03 unchanged)."""
        orient = str(orient).upper()
        r = self.items[self.i]
        g = self.imgs.get(r['locality'], r['name'])[1]
        H = g.shape[0]
        raw, outline = self._read(orient, r, H, 'raw')
        if raw is None:
            raise RuntimeError(f'{orient} clicks of {r["id"]} do not exist')
        names = S.internal_order(orient)
        new = np.asarray([[float(a), float(b)] for a, b in new_internal], float)
        pts = np.vstack([new, outline])
        f = self._f(self.VER[orient], r)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(T.tps_block(pts, H, r['name'], r['id'], order='internal_first') + '\n')
        # log every point against the RAW click
        n_fixed = 0
        for j, lab in enumerate(names):
            o, nw = np.asarray(raw[lab]), new[j]
            d = float(np.hypot(*(nw - o)))
            cls = 'unchanged' if d < 0.5 else 'fixed'
            n_fixed += cls == 'fixed'
            M.log_row(self.Pa.fixator_log,
                      ['id', 'orient', 'landmark', 'x_old', 'y_old', 'x_new', 'y_new', 'shift_px', 'class'],
                      [r['id'], orient, lab, f'{o[0]:.2f}', f'{o[1]:.2f}', f'{nw[0]:.2f}', f'{nw[1]:.2f}',
                       f'{d:.2f}', cls])
        other = 'CCW' if orient == 'CW' else 'CW'
        oth = self._read(other, r, H, 'verified')[0] if r[other.lower()] else None
        err = self.errors({names[j]: new[j] for j in range(N_INTERNAL)}, oth)
        maxdev = max(v['dist'] for v in err.values()) if err else ''
        rows = [d for d in M.read_csv(self.VER[orient] / 'manifest_verified.csv') if d['id'] != r['id']]
        rows.append({'id': r['id'], 'locality': r['locality'], 'name': r['name'], 'orient': orient,
                     'status': 'verified', 'max_dev': maxdev, 'zone': self.zone(maxdev) if err else 'n/a',
                     'changed_points': n_fixed})
        M.write_csv(self.VER[orient] / 'manifest_verified.csv', sorted(rows, key=lambda d: d['id']), COLS)
        self.rebuild(orient)
        r['_zone'] = None
        return n_fixed

    def rebuild(self, orient):
        excl = M.excluded(self.Pa)
        ids = {d['id']: d for d in M.read_csv(self.VER[orient] / 'manifest_verified.csv')
               if d['status'] == 'verified' and d['id'] not in excl}
        files = [self._f(self.VER[orient], d) for d in sorted(ids.values(), key=lambda d: d['id'])]
        return T.write_aggregate(self.VER[orient] / 'all_valves.tps', [f for f in files if f.exists()])

    def _stay(self, sid, msg):
        self._reload()
        for j, r in enumerate(self.items):
            if r['id'] == sid:
                self.i = j
                break
        d = self._do_load(self.i)
        d['msg'] = msg
        return d

    def _do_save(self, payload):
        orient = payload['orient']
        if len(payload['pts']) != N_INTERNAL:
            d = self._do_load(self.i)
            d['msg'] = 'exactly 6 points are needed'
            return d
        r = self.items[self.i]
        sid = r['id']
        if not payload.get('force'):
            H = self.imgs.get(r['locality'], r['name'])[1].shape[0]
            outline = self._read(orient, r, H, 'raw')[1]
            names = S.internal_order(orient)
            probs = CK.internal_problems(dict(zip(names, payload['pts'])), outline, self.n)
            if probs:
                return self._stay(sid, f'{orient} NOT SAVED: ' + CK.problems_text(probs)
                                  + '. Fix the points, or tick "override" if they are right.')
        n_fixed = self.save(orient, payload['pts'])
        msg = f'{orient} saved: {n_fixed} point(s) differ from the raw click'
        if n_fixed >= 3:
            msg += ' - note: 3+ points moved; fix only the wrong point (rule: gross errors only)'
        return self._stay(sid, msg)

    def _do_confirm(self, payload):
        orient = str(payload['orient']).upper()
        r = self.items[self.i]
        H = self.imgs.get(r['locality'], r['name'])[1].shape[0]
        cur = self._read(orient, r, H, 'verified')[0]          # verified if it exists, else raw
        self.save(orient, [cur[l] for l in S.internal_order(orient)])
        return self._stay(r['id'], f'{orient} confirmed as shown')

    def _do_confirm_both(self, _=None):
        r = self.items[self.i]
        H = self.imgs.get(r['locality'], r['name'])[1].shape[0]
        for o in ('CW', 'CCW'):
            if r[o.lower()]:
                cur = self._read(o, r, H, 'verified')[0]       # keeps an earlier re-click
                self.save(o, [cur[l] for l in S.internal_order(o)])
        return self._stay(r['id'], 'both confirmed')

    def _do_exclude(self, reason=''):
        r = self.items[self.i]
        if not reason:
            d = self._do_load(self.i)
            d['msg'] = 'choose a reason first'
            return d
        M.set_excluded(self.Pa, r['id'], True, 'fixator', reason)
        r['excluded'] = True
        for o in ('CW', 'CCW'):
            self.rebuild(o)
        nxt = self.i
        self._reload()
        d = self._do_load(min(nxt, max(0, len(self.items) - 1))) if self.items else self._empty('no valves left')
        d['msg'] = 'excluded (for all steps)'
        return d

    def _set(self, attr, val):
        if attr == 'loc_filter' and self.blind:
            val = 'all'
        setattr(self, attr, val)
        self._reload()
        return self._do_load(0)

    def callbacks(self):
        return {'load': self._do_load, 'next': lambda _=0: self._do_load(self.i + 1),
                'prev': lambda _=0: self._do_load(self.i - 1),
                'show': lambda v: self._set('show', v), 'loc': lambda v: self._set('loc_filter', v),
                'zone': lambda v: self._set('zone_filter', v),
                'bg': lambda v: (setattr(self, 'bg', v), self._do_load(self.i))[1],
                'cmpsrc': lambda v: (setattr(self, 'cmp_src', v), self._do_load(self.i))[1],
                'save': self._do_save, 'confirm': self._do_confirm, 'confirm_both': self._do_confirm_both,
                'exclude': self._do_exclude}


def stats(paths, zone_green=6.0, zone_orange=15.0):
    fx = FixatorBackend(paths, zone_green, zone_orange, show='all')
    ver = fx._verified()
    from collections import Counter
    z = Counter(fx._valve_zone(r) for r in fx._rows if not r['excluded'])
    done = sum(fx._is_done(r, ver) for r in fx._rows if not r['excluded'])
    print(f'=== 04 Fixator: {len(fx._rows)} valves with clicks | verified (all orientations) {done} '
          f'| excluded {sum(r["excluded"] for r in fx._rows)}')
    print(f'    zones (raw CW vs CCW, max over the 6 points): green {z["green"]} | orange {z["orange"]} '
          f'| red {z["red"]} | only one orientation {z["none"]}')
    log = M.read_csv(paths.fixator_log)
    if log:
        c = Counter(r['class'] for r in log)
        print(f"    fixator_log rows (one per point per save): unchanged {c['unchanged']} | fixed {c['fixed']}")
    return fx


def window_html(prefix='fx', zone_green=6.0, zone_orange=15.0):
    return (HTML_TEMPLATE.replace('%ZG%', f'{zone_green:g}').replace('%ZO%', f'{zone_orange:g}')
            .replace('%REASONS%', WC.reasons_options()).replace('%BG%', WC.bg_options())
            .replace('%JS_COMMON%', WC.js_common(prefix)))


HTML_TEMPLATE = r"""
<div style="font-family:sans-serif;font-size:13px;color:#fff;background:#222;padding:8px">
  <div id="fxstatus" style="margin-bottom:6px;font-size:14px">...</div>
  <div style="margin-bottom:8px">
    <button id="fxprev">&#9664; Back</button> <button id="fxnext">Next &#9654;</button>
    &nbsp; Filter: <select id="fxshow"><option value="pending">not verified</option><option value="verified">verified</option>
      <option value="excluded">excluded</option><option value="all">all</option></select>
    &nbsp; Zone: <select id="fxzone"><option value="all">all</option><option value="green">green</option>
      <option value="orange">orange</option><option value="red">red</option><option value="none">one orientation only</option></select>
    &nbsp; Background: <select id="fxbg">%BG%</select>
    &nbsp; Locality: <select id="fxloc"></select>
    &nbsp; Compare: <select id="fxsrc"><option value="raw">raw clicks (03)</option><option value="verified">verified (04)</option></select>
    <br style="line-height:2em">
    Zoom: <input id="fxzoom" type="range" min="50" max="800" value="100" style="vertical-align:middle"> <span id="fxzval">100%</span>
    &nbsp; Points: <input id="fxpt" type="range" min="0.1" max="3" value="1.5" step="0.1" style="vertical-align:middle"> <span id="fxptv">1.5</span>
  </div>
  <div style="display:flex;gap:10px;align-items:flex-start">
    <div style="flex:1 1 0;min-width:0">
      <div style="font-weight:bold;margin-bottom:3px">COMPARE &nbsp;<span style="color:#0cf">&#9679;</span> CW &nbsp;<span style="color:#f6f">&#9679;</span> CCW</div>
      <div id="wrapCmp" style="width:100%;height:560px;overflow:auto;border:1px solid #555;background:#111"><canvas id="cvCmp" style="display:block"></canvas></div>
    </div>
    <div style="flex:1 1 0;min-width:0">
      <div style="color:#ff0;font-weight:bold;margin-bottom:3px">FIX (drag the wrong point; Clear = click all 6 again)</div>
      <div id="wrapClick" style="width:100%;height:560px;overflow:auto;border:1px solid #555;background:#111"><canvas id="cvClick" style="display:block;cursor:crosshair"></canvas></div>
    </div>
    <div style="width:220px;flex:0 0 220px">
      <b>Re-click:</b>
      <label><input type="radio" name="fxo" value="CW" checked> CW</label>
      <label><input type="radio" name="fxo" value="CCW"> CCW</label>
      <div id="fxprog" style="font-weight:bold;color:#ff0;margin:4px 0">choose the orientation</div>
      <div id="fxerr" style="font-size:13px;margin:6px 0"></div>
      <button id="fxrevert" title="put the current points back">&#8634; Revert</button> <button id="fxundo">&#8630; Undo point</button> <button id="fxreset">Clear</button>
      <div style="margin-top:8px;border:1px solid #2b7;border-radius:6px;padding:6px">
        <div style="font-size:11px;color:#8fd;margin-bottom:4px">CHOSEN ORIENTATION:</div>
        <button id="fxsave" style="width:100%;background:#2b7;color:#fff;padding:8px;border:0;border-radius:4px;cursor:pointer">&#10004; Save fixed points</button>
        <label style="font-size:12px" title="save although the point check failed"><input type="checkbox" id="fxforce"> override point check</label>
        <button id="fxconfirm" style="width:100%;background:#38c;color:#fff;padding:8px;border:0;border-radius:4px;cursor:pointer;margin-top:6px">&#10004; Confirm (keep as is)</button>
      </div>
      <div style="margin-top:10px;border:1px solid #2a9d5a;border-radius:6px;padding:6px">
        <div style="font-size:11px;color:#9e9;margin-bottom:4px">BOTH AT ONCE:</div>
        <button id="fxboth" style="width:100%;background:#2a9d5a;color:#fff;padding:8px;border:0;border-radius:4px;cursor:pointer">&#10004;&#10004; Confirm both (keep as is)</button>
      </div>
      <div style="margin-top:10px"><select id="fxreason">%REASONS%</select>
        <button id="fxexc" style="background:#c62828;color:#fff;border:0;padding:4px 8px;border-radius:4px">&#10006; Exclude</button></div>
      <div id="fxmsg" style="margin-top:6px;color:#7f7"></div>
      <div style="font-size:11px;color:#bbb;margin-top:6px">Zones: <span style="color:#1a1">&#9679;</span>&le;%ZG% <span style="color:#e80">&#9679;</span>&le;%ZO% <span style="color:#e22">&#9679;</span>&gt;%ZO% px.
        Fix only gross errors (a wrong structure clicked).</div>
      <hr style="border-color:#444">
      <div style="font-weight:bold;font-size:12px">Click order:</div>
      <div id="fxhelp" style="margin:4px 0"></div>
    </div>
  </div>
</div>
<script>
(function(){
  %JS_COMMON%
  const cvC=document.getElementById('cvCmp'), ctxC=cvC.getContext('2d');
  const cvK=document.getElementById('cvClick'), ctxK=cvK.getContext('2d');
  const wrapC=document.getElementById('wrapCmp'), wrapK=document.getElementById('wrapClick');
  const status=document.getElementById('fxstatus'), errBox=document.getElementById('fxerr');
  const help=document.getElementById('fxhelp'), prog=document.getElementById('fxprog'), msg=document.getElementById('fxmsg');
  let D=null, img=new Image(), ds=1, zoom=1, newpts=[], orient=null, order=[], ptR=1.5, dragIdx=null, startpts='';
  const ZC={green:'#1a1',orange:'#e80',red:'#e22'};
  const LABS=["HP","HL","DP","DL","raphe_top","raphe_bot"];
  function fit(){ const W0=(wrapC.clientWidth||400)-4, H0=556; ds=Math.min(W0/D.W, H0/D.H, 3);
    [cvC,cvK].forEach(cv=>{ cv.width=Math.round(D.W*ds); cv.height=Math.round(D.H*ds); }); applyZoom(); }
  function applyZoom(){ [cvC,cvK].forEach(cv=>{ cv.style.width=(cv.width*zoom)+'px'; cv.style.height=(cv.height*zoom)+'px'; }); }
  function P(p){ return [p[0]*cvC.width/D.W, p[1]*cvC.height/D.H]; }
  function mark(ctx,p,c,r){ const q=P(p); const R=Math.max(0.8, r*3/zoom); ctx.beginPath(); ctx.arc(q[0],q[1],R,0,7);
    ctx.lineWidth=Math.max(2,1.4/zoom); ctx.strokeStyle=c; ctx.stroke(); }
  function base(ctx){ ctx.clearRect(0,0,cvC.width,cvC.height);
    if(img.complete&&img.naturalWidth) ctx.drawImage(img,0,0,cvC.width,cvC.height);
    if(D.outline){ ctx.beginPath(); D.outline.forEach((p,i)=>{const q=P(p); i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1]);}); ctx.closePath();
      ctx.strokeStyle='rgba(120,170,255,.5)'; ctx.lineWidth=1; ctx.stroke(); } }
  function drawCmp(){ if(!D||D.empty) return; base(ctxC);
    if(D.cw&&D.ccw&&D.errors) LABS.forEach(l=>{ const a=P(D.cw[l]),b=P(D.ccw[l]);
      ctxC.beginPath(); ctxC.moveTo(a[0],a[1]); ctxC.lineTo(b[0],b[1]); ctxC.strokeStyle=ZC[D.errors[l].zone]; ctxC.lineWidth=2; ctxC.stroke(); });
    if(D.cw) LABS.forEach(l=>mark(ctxC,D.cw[l],'#0cf',ptR));
    if(D.ccw) LABS.forEach(l=>mark(ctxC,D.ccw[l],'#f6f',ptR)); }
  function drawClick(){ if(!D||D.empty) return; base(ctxK);
    newpts.forEach((p,i)=>{ mark(ctxK,p,(D.col&&order[i])?D.col[order[i]]:'#ff0',ptR);
      const q=P(p); const R=Math.max(0.8,ptR*3/zoom); ctxK.fillStyle='#fff'; ctxK.font='bold '+Math.max(7,11/zoom)+'px sans-serif'; ctxK.fillText((i+1),q[0]+R+1,q[1]-R); }); }
  function drawAll(){ drawCmp(); drawClick(); }
  function badge(o){ const has=D[o.toLowerCase()], ver=(D.ver_orients||[]).indexOf(o)>=0;
    if(!has) return '<span style="background:#444;color:#aaa;padding:1px 7px;border-radius:3px">'+o+' missing</span>';
    if(ver) return '<span style="background:#2b7;color:#fff;padding:1px 7px;border-radius:3px;font-weight:bold">'+o+' verified</span>';
    return '<span style="background:#777;color:#fff;padding:1px 7px;border-radius:3px">'+o+' not verified</span>'; }
  function show(res){
    D=res; fillLoc(document.getElementById('fxloc'),D);
    if(D.show) document.getElementById('fxshow').value=D.show;
    if(D.zone_filter) document.getElementById('fxzone').value=D.zone_filter;
    if(D.bg) document.getElementById('fxbg').value=D.bg;
    if(D.cmp_src) document.getElementById('fxsrc').value=D.cmp_src;
    if(D.msg) msg.textContent=D.msg;
    if(D.empty){ status.textContent=D.msg||'-'; [ctxC,ctxK].forEach(c=>c.clearRect(0,0,cvC.width,cvC.height)); errBox.innerHTML=''; return; }
    newpts=[]; dragIdx=null;
    const z=D.zone?'<span style="background:'+ZC[D.zone]+';color:#fff;padding:2px 9px;border-radius:4px;font-weight:bold">'+D.zone.toUpperCase()+' '+D.maxdev+' px</span>'
                  :'<span style="background:#555;padding:2px 9px;border-radius:4px">no comparison</span>';
    status.innerHTML='['+D.idx+'/'+D.total+'] <b>'+D.locality+' / '+D.name+'</b> &nbsp; '+z+' &nbsp; '+badge('CW')+' '+badge('CCW')
      +(D.deformed==='1'?' &nbsp; <b style="color:#ce93d8">deformed</b>':'')+(D.excluded?' &nbsp; <b style="color:#e22">EXCLUDED</b>':'')
      +(D.missing?' <span style="color:#e80">['+D.missing+']</span>':'');
    if(D.errors){ let h='<b>CW vs CCW (px):</b><br>'; LABS.forEach(l=>{ h+='<span style="color:'+ZC[D.errors[l].zone]+'">&#9679;</span> '+l+': <b>'+D.errors[l].dist+'</b><br>'; });
      errBox.innerHTML=h+'<b>max: '+D.maxdev+' px</b>'; }
    else errBox.innerHTML='<i style="color:#e80">'+(D.missing||'no data')+' - no comparison</i>';
    img=new Image(); img.onload=()=>{ fit(); drawAll(); }; img.src=D.png;
    selectOrient(D.cw?'CW':'CCW');
  }
  function dirty(){ return JSON.stringify(newpts)!==startpts; }
  function selectOrient(o){ orient=o; order=(o==='CW')?D.order_cw:D.order_ccw;
    newpts=(D.cur&&D.cur[o])?D.cur[o].map(p=>p.slice()):[]; startpts=JSON.stringify(newpts);
    const rb=document.querySelector('input[name=fxo][value="'+o+'"]'); if(rb) rb.checked=true;
    help.innerHTML=(o==='CW')?D.help_cw:D.help_ccw; updProg(); drawClick(); }
  function updProg(){ prog.textContent=orient?(newpts.length<6?('clicked '+newpts.length+'/6 - now: '+order[newpts.length])
      :(dirty()?'moved - Save fixed points':'6/6 current points - drag the wrong one')):'choose the orientation'; }
  function toImg(e){ const r=cvK.getBoundingClientRect(); return [(e.clientX-r.left)/r.width*D.W,(e.clientY-r.top)/r.height*D.H]; }
  function nearest(pt){ let bi=-1,bd=1e9; newpts.forEach((p,i)=>{ const d=Math.hypot(p[0]-pt[0],p[1]-pt[1]); if(d<bd){bd=d;bi=i;} }); return (bd<(14/(ds*zoom)))?bi:-1; }
  cvK.addEventListener('mousedown',e=>{ if(!orient||!D||D.empty) return; const pt=toImg(e), ni=nearest(pt);
    if(ni>=0) dragIdx=ni; else if(newpts.length<6){ newpts.push(pt); updProg(); drawClick(); } });
  cvK.addEventListener('mousemove',e=>{ if(dragIdx==null) return; newpts[dragIdx]=toImg(e); drawClick(); });
  window.addEventListener('mouseup',()=>{ if(dragIdx!=null){ dragIdx=null; updProg(); } });
  document.querySelectorAll('input[name=fxo]').forEach(rb=>rb.onchange=()=>selectOrient(rb.value));
  document.getElementById('fxundo').onclick=()=>{ newpts.pop(); updProg(); drawClick(); };
  document.getElementById('fxreset').onclick=()=>{ newpts=[]; updProg(); drawClick(); };
  document.getElementById('fxrevert').onclick=()=>{ selectOrient(orient); };
  document.getElementById('fxsave').onclick=()=>{ if(newpts.length!==6){ msg.textContent='Exactly 6 points are needed.'; return; }
    msg.textContent='saving...'; const fo=document.getElementById('fxforce'); const keep=newpts.slice(), ko=orient; call('save',[{orient:orient,pts:newpts,force:fo.checked}]).then(r=>{fo.checked=false; show(r);
      if(String(r.msg||'').indexOf('NOT SAVED')>=0){ selectOrient(ko); newpts=keep; updProg(); drawClick(); } }); };
  // the fix panel is pre-filled, so "unsaved" means: points moved but not saved
  document.getElementById('fxconfirm').onclick=()=>{ msg.textContent='confirming...'; call('confirm',[{orient:orient}]).then(show); };
  document.getElementById('fxboth').onclick=()=>{ msg.textContent='confirming both...'; call('confirm_both',[0]).then(show); };
  document.getElementById('fxexc').onclick=()=>{ const r=document.getElementById('fxreason').value;
    if(!r){ msg.textContent='Choose a reason for the exclusion.'; return; } call('exclude',[r]).then(show); };
  const zin=document.getElementById('fxzoom');
  zin.oninput=function(){ zoom=this.value/100; document.getElementById('fxzval').textContent=this.value+'%'; applyZoom(); drawAll(); };
  document.getElementById('fxpt').oninput=function(){ ptR=parseFloat(this.value); document.getElementById('fxptv').textContent=this.value; drawAll(); };
  let navWarned=false;
  function nav(fn){ if(dirty()&&!navWarned){ navWarned=true;
      msg.textContent='Unsaved moved points - press the arrow again to discard them, or Save.'; return; }
    navWarned=false; fn(); }
  document.getElementById('fxprev').onclick=()=>nav(()=>call('prev',[0]).then(show));
  document.getElementById('fxnext').onclick=()=>nav(()=>call('next',[0]).then(show));
  document.getElementById('fxshow').onchange=function(){ call('show',[this.value]).then(show); };
  document.getElementById('fxloc').onchange=function(){ call('loc',[this.value]).then(show); };
  document.getElementById('fxzone').onchange=function(){ call('zone',[this.value]).then(show); };
  document.getElementById('fxbg').onchange=function(){ call('bg',[this.value]).then(show); };
  document.getElementById('fxsrc').onchange=function(){ call('cmpsrc',[this.value]).then(show); };
  let sync=false; function ss(a,b){ a.addEventListener('scroll',()=>{ if(sync)return; sync=true; b.scrollTop=a.scrollTop; b.scrollLeft=a.scrollLeft; sync=false; }); }
  ss(wrapC,wrapK); ss(wrapK,wrapC);
  call('load',[0]).then(show);
})();
</script>
"""
