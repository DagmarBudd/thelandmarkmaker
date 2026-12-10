"""
win_outline.py
==============
Step 02: check and correct the automatic outlines of step 01 (canvas window).

Input : 01_outline_auto/<loc>/<stem>.tps (+ _contour.csv), the crops, selection.csv
Output: 02_outline/<loc>/<stem>.tps (62 points, CW order), _landmarks.csv,
        _contour.csv, img_<variant>/<stem>_overlay.png, manifest.csv, all_valves.tps,
        _main/outline_log.csv, shared exclusions in _main/excluded.txt

Statuses: accepted (outline kept as it came from 01), corrected (edited with Cut / Add),
excluded (with a reason; shared by all later steps). Only accepted + corrected go on.

Only the CW outline is stored. Step 03 shows it in CCW order for the CCW session
(scheme.outline_cw_to_ccw), so both sessions use exactly the same outline.

Fixed against phase 1: after Cut / Add the outline is rebuilt WITHOUT any
symmetrisation, and an empty mask gives no outline instead of a crash.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

import blind as B
import manifest as M
import outline as O
import scheme as S
import tps_io as T
import win_common as WC
from lm_config import N_PER_SIDE

DONE = {'accepted', 'corrected', 'excluded'}
COLS = ['id', 'locality', 'name', 'status', 'auto_status', 'auto_flags', 'apex_dev_px', 'solidity', 'aspect',
        'area_frac', 'deformed']


class OutlineBackend:
    def __init__(self, paths, show='pending', variants=('original',), enh=(2.0, 8, 1.0), bg_mode='original',
                 prefetch_local=False, n=N_PER_SIDE, blind=True):
        self.P = paths
        self.blind = bool(blind)
        self.codes = B.codes(paths) if self.blind else {}
        self.SRC = Path(paths.outline_auto)
        self.OUT = Path(paths.outline)
        self.OUT.mkdir(parents=True, exist_ok=True)
        self.n = n
        self.show = show
        self.variants = tuple(variants)
        self.enh = tuple(enh)
        self.bg_mode = bg_mode
        self.loc_filter = 'all'
        img_dir = WC.prefetch(paths.input) if prefetch_local else paths.input
        self.imgs = WC.ImageCache(img_dir)
        self.sel = M.selection_by_sid(paths.input)
        self._rows = B.sort_rows(self._list(), paths, '02_outline', self.blind)
        self._localities = sorted({r['locality'] for r in self._rows})
        self._reload()

    # ---------------- list + state ----------------
    def _list(self):
        auto = M.read_csv(self.SRC / 'manifest.csv')
        if not auto:
            raise RuntimeError(f'{self.SRC}/manifest.csv is missing - run notebook 01 first.')
        mine = {r['id']: r for r in M.read_csv(self.OUT / 'manifest.csv')}
        excl = M.excluded(self.P)
        rows = []
        for a in auto:
            sid = a['id']
            st = mine.get(sid, {}).get('status', '')
            if sid in excl:
                st = 'excluded'
            elif st == 'excluded':
                st = ''                      # inclusion restored elsewhere
            rows.append({'id': sid, 'locality': a['locality'], 'name': a['name'], 'status': st,
                         'auto_status': a.get('status', ''), 'auto_flags': a.get('flags', ''),
                         'apex_dev_px': mine.get(sid, {}).get('apex_dev_px', a.get('apex_dev_px', '')),
                         'solidity': mine.get(sid, {}).get('solidity', a.get('solidity', '')),
                         'aspect': mine.get(sid, {}).get('aspect', a.get('aspect', '')),
                         'area_frac': mine.get(sid, {}).get('area_frac', a.get('area_frac', '')),
                         'deformed': self.sel.get(sid, {}).get('deformed', a.get('deformed', ''))})
        return rows

    def _keep(self, r):
        st, f = r['status'], self.show
        if f == 'pending':
            return st not in DONE
        if f == 'problem':
            return st not in DONE and r['auto_status'] in ('review', 'fail')
        if f == 'done':
            return st in ('accepted', 'corrected')
        if f == 'excluded':
            return st == 'excluded'
        return True

    def _reload(self):
        self.items = [r for r in self._rows if self._keep(r)
                      and (self.loc_filter == 'all' or r['locality'] == self.loc_filter)]
        self.i = 0

    def remaining(self):
        return sum(1 for r in self._rows if r['status'] not in DONE)

    def _write_manifest(self):
        M.write_csv(self.OUT / 'manifest.csv', sorted(self._rows, key=lambda r: (r['locality'], r['name'])), COLS)

    def _rebuild_aggregate(self):
        ok = {r['id'] for r in self._rows if r['status'] in ('accepted', 'corrected')}
        files = [self.OUT / r['locality'] / f"{Path(r['name']).stem}.tps" for r in self._rows if r['id'] in ok]
        T.write_aggregate(self.OUT / 'all_valves.tps', [f for f in files if f.exists()])

    # ---------------- one valve ----------------
    def _prior(self, r):
        return O.prior_from_selection(self.sel.get(r['id'], {}))

    def _saved(self, r, H):
        """Outline to show: the corrected one from 02 if it exists, else the automatic one."""
        stem = Path(r['name']).stem
        for base in (self.OUT, self.SRC):
            t = base / r['locality'] / f'{stem}.tps'
            if t.exists():
                pts, _ = T.read_img_points(t, H)
                cf = base / r['locality'] / f'{stem}_contour.csv'
                contour = np.loadtxt(cf, delimiter=',', skiprows=1) if cf.exists() else pts.copy()
                return pts, contour
        return None, None

    def _res_from_pts(self, pts, contour, H, W):
        q = O.quality(contour, H, W)
        flags = O.qc_flags(q)
        ad = O.apex_dev(pts, self._prior(self.items[self.i]))
        if ad is not None and ad > O.APEX_TOL_PX:
            flags.append('apex')
        return dict(pts=pts, labels=S.outline_labels(self.n, 'CW'), contour=contour,
                    status='review' if flags else 'ok', flags=','.join(flags) or 'OK',
                    apex_dev_px=ad if ad is not None else '', **q)

    def _derive(self):
        """Mask -> outline after an edit. No symmetrisation; empty mask -> no outline."""
        H, W = self.g.shape
        if self.mask is not None and self.mask.sum() > 0:
            self.res = O.mask_to_result(self.mask, H, W, self.n, prior=self._prior(self.items[self.i]))
        else:
            self.res = None

    def _render(self):
        bg = O.background(self.bg_mode, self.g, self.gc, self.enh)
        return WC.png_b64(O.draw_outline(bg, self.res, self.n, self._prior(self.items[self.i]), r=3))

    def _payload(self, msg=''):
        H, W = self.g.shape
        cur = self.items[self.i]
        if self.res is None:
            msg = (msg + ' - no outline: draw it with Add or exclude the valve').strip(' -')
        d = {'png': self._render(), 'w': W, 'h': H, 'idx': self.i, 'total': len(self.items),
                'remaining': self.remaining(), 'locality': cur['locality'], 'name': cur['name'],
                'status': cur['status'], 'auto_status': cur['auto_status'], 'auto_flags': cur['auto_flags'],
                'deformed': cur['deformed'],
                'sol': self.res['solidity'] if self.res else None,
                'apex_dev': self.res.get('apex_dev_px', '') if self.res else '',
                'undo': len(self.history), 'bg': self.bg_mode, 'show': self.show,
                'localities': self._localities, 'loc_filter': self.loc_filter, 'msg': msg}
        return B.mask_payload(d, self.codes.get(cur['id'], '?')) if self.blind else d

    def _empty(self):
        return {'empty': True, 'msg': 'no valves in this filter', 'remaining': self.remaining(), 'show': self.show,
                'localities': [] if self.blind else self._localities, 'loc_filter': self.loc_filter}

    def _do_load(self, i):
        if not self.items:
            return self._empty()
        self.i = int(i) % len(self.items)
        r = self.items[self.i]
        self.gc, self.g = self.imgs.get(r['locality'], r['name'])
        H, W = self.g.shape
        self.history, self.edited = [], False
        pts, contour = self._saved(r, H)
        if pts is None:
            self.mask, self.res = None, None
        else:
            self.mask = O.mask_from_points(contour, H, W)
            self.res = self._res_from_pts(pts, contour, H, W)
        return self._payload()

    def _push(self):
        if self.mask is not None:
            self.history.append(self.mask.copy())
            self.history = self.history[-30:]

    def _do_cut(self, pts):
        if self.mask is None:
            return self._payload('nothing to cut')
        self._push()
        self.edited = True
        H, W = self.g.shape
        self.mask = O.apply_cut(self.mask, [[int(a), int(b)] for a, b in pts], keep_pt=(W // 2, H // 2))
        self._derive()
        return self._payload('cut')

    def _do_add(self, pts):
        if self.mask is None:
            self.mask = np.zeros(self.g.shape[:2], np.uint8)
        self._push()
        self.edited = True
        self.mask = O.apply_add(self.mask, [[int(a), int(b)] for a, b in pts])
        self._derive()
        return self._payload('added')

    def _do_undo(self):
        if not self.history:
            return self._payload('nothing to undo')
        self.mask = self.history.pop()
        self.edited = bool(self.history)
        self._derive()
        return self._payload('undone')

    def _advance(self, msg):
        if self.i + 1 >= len(self.items):
            d = self._payload(msg + ' - end of filter')
            return d
        d = self._do_load(self.i + 1)
        d['msg'] = msg
        return d

    def _set_status(self, r, status):
        for row in self._rows:
            if row['id'] == r['id']:
                row['status'] = status
                if self.res is not None:
                    for k in ('apex_dev_px', 'solidity', 'aspect', 'area_frac'):
                        row[k] = self.res.get(k, row.get(k, ''))
        self._write_manifest()
        self._rebuild_aggregate()

    def _do_accept(self):
        r = self.items[self.i]
        if self.res is None:
            return self._payload('no outline to save - draw it with Add or exclude')
        # a valve corrected earlier stays 'corrected' when it is saved again without a new edit
        st = 'corrected' if (self.edited or r['status'] == 'corrected') else 'accepted'
        if r['id'] in M.excluded(self.P):          # saving a valve = restoring it
            M.set_excluded(self.P, r['id'], False, 'outline', 'saved again')
        O.save_outline(self.OUT, r['locality'], r['name'], r['id'], self.g, self.res, self.gc, self.variants,
                       self.enh, self._prior(r), self.n)
        self._set_status(r, st)
        M.log_row(self.P.outline_log, ['id', 'status', 'reason', 'apex_dev_px'],
                  [r['id'], st, '', self.res.get('apex_dev_px', '')])
        return self._advance('saved: ' + st)

    def _do_exclude(self, reason=''):
        if not reason:
            return self._payload('choose a reason first')
        r = self.items[self.i]
        M.set_excluded(self.P, r['id'], True, 'outline', reason)
        M.log_row(self.P.outline_log, ['id', 'status', 'reason', 'apex_dev_px'], [r['id'], 'excluded', reason, ''])
        self._set_status(r, 'excluded')
        return self._advance('excluded (for all steps; files kept, can be restored)')

    def _do_show(self, show):
        self.show = show
        self._reload()
        return self._do_load(0)

    def _do_loc(self, loc):
        if self.blind:
            loc = 'all'
        self.loc_filter = loc
        self._reload()
        return self._do_load(0)

    def _do_bg(self, mode):
        self.bg_mode = mode
        return self._payload('background: ' + mode) if self.items else self._empty()

    def callbacks(self):
        return {'load': self._do_load, 'cut': self._do_cut, 'add': self._do_add, 'undo': self._do_undo,
                'accept': self._do_accept, 'exclude': self._do_exclude, 'show': self._do_show,
                'loc': self._do_loc, 'bg': self._do_bg}


def copy_accepted_from_auto(paths, n=N_PER_SIDE):
    """Optional shortcut: accept every 'ok' valve of step 01 without opening it
    (copies the files, status 'accepted'). 'review' and 'fail' still go through the window."""
    src, out = Path(paths.outline_auto), Path(paths.outline)
    rows = {r['id']: r for r in M.read_csv(out / 'manifest.csv')}
    excl = M.excluded(paths)
    k = 0
    for a in M.read_csv(src / 'manifest.csv'):
        if a['status'] != 'ok' or a['id'] in excl or rows.get(a['id'], {}).get('status') in DONE:
            continue
        stem = Path(a['name']).stem
        (out / a['locality']).mkdir(parents=True, exist_ok=True)
        for suf in ('.tps', '_landmarks.csv', '_contour.csv'):
            f = src / a['locality'] / f'{stem}{suf}'
            if f.exists():
                shutil.copy2(f, out / a['locality'] / f.name)
        for d in (src / a['locality']).glob('img_*'):
            f = d / f'{stem}_overlay.png'
            if f.exists():
                (out / a['locality'] / d.name).mkdir(exist_ok=True)
                shutil.copy2(f, out / a['locality'] / d.name / f.name)
        rows[a['id']] = {'id': a['id'], 'locality': a['locality'], 'name': a['name'], 'status': 'accepted',
                         'auto_status': 'ok', 'auto_flags': a.get('flags', ''), 'apex_dev_px': a.get('apex_dev_px', ''),
                         'solidity': a.get('solidity', ''), 'aspect': a.get('aspect', ''),
                         'area_frac': a.get('area_frac', ''), 'deformed': a.get('deformed', '')}
        M.log_row(paths.outline_log, ['id', 'status', 'reason', 'apex_dev_px'],
                  [a['id'], 'accepted', 'bulk_ok_from_01', a.get('apex_dev_px', '')])
        k += 1
    allrows = sorted(rows.values(), key=lambda r: (r['locality'], r['name']))
    M.write_csv(out / 'manifest.csv', allrows, COLS)
    files = [out / r['locality'] / f"{Path(r['name']).stem}.tps" for r in allrows
             if r['status'] in ('accepted', 'corrected')]
    T.write_aggregate(out / 'all_valves.tps', [f for f in files if f.exists()])
    print(f'accepted without opening: {k} valves with status ok in step 01')
    return k


def stats(paths):
    rows = M.read_csv(Path(paths.outline_auto) / 'manifest.csv')
    mine = {r['id']: r['status'] for r in M.read_csv(Path(paths.outline) / 'manifest.csv')}
    excl = M.excluded(paths)
    for r in rows:
        r['st'] = 'excluded' if r['id'] in excl else mine.get(r['id'], '')
    return WC.stats_table(rows, 'st', {'accepted', 'corrected'}, '=== 02 outline: state per locality ===')


def window_html(prefix='lo'):
    return (HTML_TEMPLATE.replace('%REASONS%', WC.reasons_options()).replace('%BG%', WC.bg_options())
            .replace('%JS_COMMON%', WC.js_common(prefix)))


HTML_TEMPLATE = r"""
<div style="font-family:sans-serif;font-size:13px">
  <div style="margin-bottom:5px">
    <button id="loprev">&#9664;</button><button id="lonext">&#9654;</button>
    <button id="loundo">&#8630; Undo</button>
    <button id="loacc" style="background:#1b5e20;color:#fff">&#10004; Save + next</button>
    <select id="loreason">%REASONS%</select>
    <button id="loexc" style="background:#c62828;color:#fff">&#10006; Exclude</button>
  </div>
  <div style="margin-bottom:5px">
    Tool: <select id="lotool"><option value="cut">Cut: left = line, right = apply</option>
      <option value="add">Add: left = area, right = apply</option></select>
    <button id="louse" style="background:#f9a825">Apply</button>
    &nbsp; Filter: <select id="lofilter"><option value="pending">not done (resume)</option>
      <option value="problem">problems from 01</option><option value="done">done</option>
      <option value="excluded">excluded</option><option value="all">all</option></select>
    &nbsp; Locality: <select id="loloc"></select>
    &nbsp; Background: <select id="lobg">%BG%</select>
    &nbsp; Zoom: <input id="lozoom" type="range" min="50" max="400" value="100" style="vertical-align:middle"><span id="lozlab">100%</span>
  </div>
  <div id="lostatus" style="margin:4px 0">loading...</div>
  <div style="width:100%;height:620px;overflow:auto;border:1px solid #ccc">
    <canvas id="locanvas" style="cursor:crosshair;display:block"></canvas></div>
  <div style="font-size:12px;color:#555">Good outline: just <b>Save + next</b>. Bad outline: Cut / Add, then Save + next.
    Red triangles = automatic apices, magenta crosses = apex clicks from the crop project.</div>
</div>
<script>
(function(){
  %JS_COMMON%
  const cv=document.getElementById('locanvas'), ctx=cv.getContext('2d'), status=document.getElementById('lostatus');
  let idx=0,tool='cut',pts=[],zoom=1,img=new Image();
  function applyZoom(){cv.style.width=(cv.width*zoom)+'px';}
  function drawPts(){ctx.lineWidth=2;ctx.strokeStyle=(tool==='add'?'#00e5ff':'yellow');ctx.fillStyle=ctx.strokeStyle;
    for(let k=0;k<pts.length;k++){const p=pts[k];
      if(k===0){ctx.beginPath();ctx.arc(p[0],p[1],4,0,2*Math.PI);ctx.fill();}
      else{const q=pts[k-1];ctx.beginPath();ctx.moveTo(q[0],q[1]);ctx.lineTo(p[0],p[1]);ctx.stroke();}}}
  function redraw(){ctx.clearRect(0,0,cv.width,cv.height); if(img.complete) ctx.drawImage(img,0,0); drawPts();}
  function show(d){
    fillLoc(document.getElementById('loloc'),d);
    if(d.show) document.getElementById('lofilter').value=d.show;
    if(d.empty){status.innerHTML=d.msg+' &nbsp; <small>left: '+(d.remaining||0)+'</small>';cv.width=1;cv.height=1;pts=[];return;}
    cv.width=d.w; cv.height=d.h; applyZoom(); idx=d.idx; pts=[];
    img=new Image(); img.onload=redraw; img.src=d.png;
    if(d.bg) document.getElementById('lobg').value=d.bg;
    const fl=d.status;
    const badge=fl==='accepted'||fl==='corrected'?'<span style="color:#2e7d32">&#10004; '+fl+'</span>':
                fl==='excluded'?'<span style="color:#c62828">&#10006; excluded</span>':'<span style="color:#888">&#8226; not done</span>';
    status.innerHTML='['+(d.idx+1)+'/'+d.total+'] <b>'+d.locality+'</b> / '+d.name+' &nbsp; '+badge
      +' &nbsp; 01: '+d.auto_status+' ('+d.auto_flags+')'+(d.deformed==='1'?' &nbsp; <b style="color:#6a1b9a">deformed</b>':'')
      +' &nbsp; sol='+(d.sol||'-')+' &nbsp; apex dev='+(d.apex_dev===''?'-':d.apex_dev+' px')
      +' &nbsp; '+(d.msg||'')+' <small style="color:#999">(undo:'+(d.undo||0)+', left:'+(d.remaining||0)+')</small>';
  }
  function toImg(e){const r=cv.getBoundingClientRect();return [Math.round((e.clientX-r.left)*(cv.width/r.width)),Math.round((e.clientY-r.top)*(cv.height/r.height))];}
  function execute(){
    if(tool==='cut'&&pts.length>=2) call('cut',[pts]).then(show);
    else if(tool==='add'&&pts.length>=3) call('add',[pts]).then(show);}
  cv.addEventListener('contextmenu',e=>e.preventDefault());
  cv.addEventListener('mousedown',function(e){e.preventDefault(); if(e.button===2){execute();} else {pts.push(toImg(e)); redraw();}});
  document.getElementById('lotool').onchange=function(){tool=this.value;pts=[];redraw();};
  document.getElementById('louse').onclick=execute;
  document.getElementById('loundo').onclick=()=>call('undo').then(show);
  document.getElementById('loacc').onclick=()=>call('accept').then(show);
  document.getElementById('loexc').onclick=function(){const r=document.getElementById('loreason').value;
    if(!r){status.innerHTML='<b style="color:#c62828">Choose a reason for the exclusion.</b>';return;} call('exclude',[r]).then(show);};
  document.getElementById('loprev').onclick=()=>call('load',[Math.max(0,idx-1)]).then(show);
  document.getElementById('lonext').onclick=()=>call('load',[idx+1]).then(show);
  document.getElementById('lofilter').onchange=function(){call('show',[this.value]).then(show);};
  document.getElementById('loloc').onchange=function(){call('loc',[this.value]).then(show);};
  document.getElementById('lobg').onchange=function(){call('bg',[this.value]).then(show);};
  const zin=document.getElementById('lozoom'),zlab=document.getElementById('lozlab');
  zin.oninput=function(){zoom=this.value/100;zlab.textContent=this.value+'%';applyZoom();};
  call('load',[0]).then(show);
})();
</script>
"""
