"""
win_internal.py
===============
Step 03: clicking the 6 internal points, one orientation per session (CW or CCW).

Input : 02_outline (accepted + corrected valves), the crops
Output: 03_internal_<cw|ccw>/<loc>/<stem>.tps   68 points, ORDER=internal_first,
                                                 internal 1-6 + outline 7-68 in the
                                                 order of the session's orientation
        manifest_internal.csv, all_valves.tps (done, not excluded), landmarks.csv,
        pairs.csv, sliders.csv, scheme.json, optional overlays and YOLO-pose data

CW and CCW are two independent replicates for the measurement error:
  * click them in separate sessions (ideally on different days),
  * the CCW window never shows the CW points and vice versa,
  * the files written here are the RAW replicates; step 05 computes the
    measurement error from them, step 04 (Fixator) writes corrected copies elsewhere.

The outline is the same in both sessions (from 02); only its order differs.
"""
from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import cv2
import numpy as np

import blind as B
import checks as CK
import manifest as M
import outline as O
import scheme as S
import tps_io as T
import win_common as WC
from lm_config import N_INTERNAL, N_PER_SIDE, N_TOTAL

DONE = {'done', 'excluded'}
COLS = ['id', 'locality', 'name', 'status', 'orient', 'outline_status', 'deformed', 'saved_at', 'forced']
LOG_COLS = ['id', 'orient', 'action', 'n_problems', 'forced', 'problems']


def outline_for(paths, locality, name, H, orient, n=N_PER_SIDE):
    """The checked outline from 02 in image coordinates, in the order of `orient`."""
    t = Path(paths.outline) / locality / f'{Path(name).stem}.tps'
    pts, _ = T.read_img_points(t, H)
    return pts if str(orient).upper() == 'CW' else S.outline_cw_to_ccw(pts, n)


def write_globals(out_dir, orient, n=N_PER_SIDE):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    M.write_csv(out / 'pairs.csv', [{'right': a, 'left': b} for a, b in S.pairs68(orient, n)], ['right', 'left'])
    M.write_csv(out / 'sliders.csv', [{'before': a, 'slide': b, 'after': c} for a, b, c in S.sliders68(n)],
                ['before', 'slide', 'after'])
    (out / 'scheme.json').write_text(json.dumps(S.scheme_dict(orient, n), indent=2, ensure_ascii=False))


class InternalBackend:
    def __init__(self, paths, orient, show='pending', variants=(), enh=(2.0, 8, 1.0), bg_mode='original',
                 prefetch_local=False, yolo_export=False, n=N_PER_SIDE, blind=True):
        self.Pa = paths
        self.blind = bool(blind)
        self.codes = B.codes(paths) if self.blind else {}
        self.orient = str(orient).upper()
        self.OUT = Path(paths.internal(self.orient))
        self.OUT.mkdir(parents=True, exist_ok=True)
        self.n = n
        self.show = show
        self.variants = tuple(variants)
        self.enh = tuple(enh)
        self.bg_mode = bg_mode
        self.yolo = yolo_export
        self.loc_filter = 'all'
        self.names = S.internal_order(self.orient)
        self.colors = [S.COLOR_HEX[x] for x in self.names]
        self.hints = [S.HINT[x] for x in self.names]
        img_dir = WC.prefetch(paths.input) if prefetch_local else paths.input
        self.imgs = WC.ImageCache(img_dir)
        self.sel = M.selection_by_sid(paths.input)
        self._rows = B.sort_rows(self._list(), paths, f'03_internal_{self.orient}', self.blind)
        self._localities = sorted({r['locality'] for r in self._rows})
        write_globals(self.OUT, self.orient, n)
        self._reload()

    def _list(self):
        outl = M.read_csv(Path(self.Pa.outline) / 'manifest.csv')
        if not outl:
            raise RuntimeError(f'{self.Pa.outline}/manifest.csv is missing - finish notebook 02 first.')
        mrows = {r['id']: r for r in M.read_csv(self.OUT / 'manifest_internal.csv')}
        mine = {k: r.get('status', '') for k, r in mrows.items()}
        excl = M.excluded(self.Pa)
        rows = []
        for o in outl:
            if o['status'] not in ('accepted', 'corrected') and o['id'] not in excl:
                continue                       # outline not finished yet
            if o['status'] == 'excluded' and o['id'] not in mine:
                continue
            st = mine.get(o['id'], '')
            if o['id'] in excl:
                st = 'excluded'
            elif st == 'excluded':
                st = 'done' if self._file(o['locality'], o['name']).exists() else ''
            rows.append({'id': o['id'], 'locality': o['locality'], 'name': o['name'], 'status': st,
                         'orient': self.orient, 'outline_status': o['status'],
                         'deformed': self.sel.get(o['id'], {}).get('deformed', o.get('deformed', '')),
                         'saved_at': mrows.get(o['id'], {}).get('saved_at', ''),
                         'forced': mrows.get(o['id'], {}).get('forced', '')})
        return rows

    def _file(self, loc, name):
        return self.OUT / loc / f'{Path(name).stem}.tps'

    def _keep(self, r):
        if self.show == 'pending':
            return r['status'] not in DONE
        if self.show == 'done':
            return r['status'] == 'done'
        if self.show == 'excluded':
            return r['status'] == 'excluded'
        return True

    def _reload(self):
        self.items = [r for r in self._rows if self._keep(r)
                      and (self.loc_filter == 'all' or r['locality'] == self.loc_filter)]
        self.i = 0

    def remaining(self):
        return sum(1 for r in self._rows if r['status'] not in DONE)

    # ---------------- drawing ----------------
    def _bg_outline(self, variant=None):
        bg = O.background(variant or self.bg_mode, self.g, self.gc, self.enh)
        P, n = self.outline, self.n
        right, left = (0, 128, 255), (0, 220, 0)                 # same colours as in 02
        first, second = (right, left) if self.orient == 'CW' else (left, right)
        cv2.polylines(bg, [P.astype(np.int32)], True, (255, 140, 0), 1)
        for (x, y) in P[1:n + 1]:
            cv2.circle(bg, (int(x), int(y)), 2, first, -1)
        for (x, y) in P[n + 2:2 * n + 2]:
            cv2.circle(bg, (int(x), int(y)), 2, second, -1)
        cv2.drawMarker(bg, tuple(P[0].astype(int)), (0, 0, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)
        cv2.drawMarker(bg, tuple(P[n + 1].astype(int)), (0, 0, 255), cv2.MARKER_TRIANGLE_DOWN, 14, 2)
        return bg

    def _draw_pts(self, over, kpts):
        for i, p in enumerate(kpts):
            if p is None:
                continue
            bgr = WC.hex2bgr(self.colors[i])
            cv2.circle(over, (int(p[0]), int(p[1])), 5, bgr, -1)
            cv2.circle(over, (int(p[0]), int(p[1])), 5, (0, 0, 0), 1)
            cv2.putText(over, str(i + 1), (int(p[0]) + 6, int(p[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 190), 1, cv2.LINE_AA)
        return over

    # ---------------- load ----------------
    def _saved_kpts(self, r, H):
        f = self._file(r['locality'], r['name'])
        if not f.exists():
            return [None] * N_INTERNAL
        pts, meta = T.read_img_points(f, H)
        if len(pts) != N_TOTAL or meta.get('ORDER') != 'internal_first':
            return [None] * N_INTERNAL
        return [[float(a), float(b)] for a, b in pts[:N_INTERNAL]]

    def _payload(self, msg=''):
        H, W = self.g.shape
        cur = self.items[self.i]
        d = {'png': WC.png_b64(self._bg_outline()), 'w': W, 'h': H, 'idx': self.i, 'total': len(self.items),
                'remaining': self.remaining(), 'locality': cur['locality'], 'name': cur['name'],
                'status': cur['status'], 'deformed': cur['deformed'],
                'kpts': self.kpts, 'names': self.names, 'hints': self.hints, 'colors': self.colors,
                'orient': self.orient, 'bg': self.bg_mode, 'show': self.show, 'localities': self._localities,
                'loc_filter': self.loc_filter, 'msg': msg, 'excluded_other': cur['id'] in M.excluded(self.Pa)}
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
        H = self.g.shape[0]
        self.outline = outline_for(self.Pa, r['locality'], r['name'], H, self.orient, self.n)
        self.kpts = self._saved_kpts(r, H)
        return self._payload()

    # ---------------- save / exclude ----------------
    def _write_manifest(self):
        M.write_csv(self.OUT / 'manifest_internal.csv', sorted(self._rows, key=lambda r: r['id']), COLS)

    def _log(self, r, action, probs=(), forced=False):
        M.log_row(Path(self.Pa.main) / 'internal_log.csv', LOG_COLS,
                  [r['id'], self.orient, action, len(probs), int(bool(forced)), CK.problems_text(probs)])

    def rebuild(self):
        """all_valves.tps + landmarks.csv from the valves that are done and not excluded."""
        excl = M.excluded(self.Pa)
        keep = [r for r in self._rows if r['status'] == 'done' and r['id'] not in excl]
        files = [self._file(r['locality'], r['name']) for r in keep]
        files = [f for f in files if f.exists()]
        T.write_aggregate(self.OUT / 'all_valves.tps', files)
        labels = S.labels68(self.orient, self.n)
        rows = []
        for r, f in zip(keep, files):
            pts, meta, _ = T.read_tps(f)
            for k, (x, y) in enumerate(pts, 1):
                rows.append({'id': r['id'], 'locality': r['locality'], 'point': k, 'label': labels[k - 1],
                             'x_tps': f'{x:.4f}', 'y_tps': f'{y:.4f}'})
        M.write_csv(self.OUT / 'landmarks.csv', rows, ['id', 'locality', 'point', 'label', 'x_tps', 'y_tps'])
        return len(files)

    def _advance(self, msg):
        if self.i + 1 >= len(self.items):
            return self._payload(msg + ' - end of filter')
        d = self._do_load(self.i + 1)
        d['msg'] = msg
        return d

    def _do_save(self, kpts, force=False):
        if len(kpts) != N_INTERNAL or any(p is None for p in kpts):
            return self._payload('place all 6 points first')
        r = self.items[self.i]
        H, W = self.g.shape
        new = [[float(a), float(b)] for a, b in kpts]
        if r['id'] in M.excluded(self.Pa) and not force:
            self.kpts = new
            return self._payload('NOT SAVED: this valve is excluded. Tick "override" and save again to include it '
                                 'in all steps again.')
        probs = CK.internal_problems(dict(zip(self.names, new)), self.outline, self.n)
        if probs and not force:
            self.kpts = new
            self._log(r, 'refused', probs)
            return self._payload('NOT SAVED: ' + CK.problems_text(probs)
                                 + '. Fix the points, or tick "override" if they are right.')
        self.kpts = new
        allp = np.vstack([np.asarray(self.kpts, float), self.outline])
        sub = self.OUT / r['locality']
        sub.mkdir(parents=True, exist_ok=True)
        stem = Path(r['name']).stem
        self._file(r['locality'], r['name']).write_text(
            T.tps_block(allp, H, r['name'], r['id'], order='internal_first') + '\n')
        for v in self.variants:
            od = sub / f'img_{v}'
            od.mkdir(exist_ok=True)
            cv2.imwrite(str(od / f'{stem}_internal.png'), self._draw_pts(self._bg_outline(v), self.kpts))
        if r['id'] in M.excluded(self.Pa):
            M.set_excluded(self.Pa, r['id'], False, f'internal_{self.orient}', 'saved again')
        r['status'] = 'done'
        r['saved_at'] = M.now()
        r['forced'] = 1 if (force and probs) else ''
        self._write_manifest()
        self.rebuild()
        self._log(r, 'saved', probs, force and bool(probs))
        msg = 'saved' + (' (override: ' + CK.problems_text(probs) + ')' if probs else '')
        if self.yolo:
            try:
                self._write_yolo(r)
                msg += ' + yolo'
            except Exception as e:                     # optional, must not block the save
                msg += f' (yolo skipped: {e})'
        return self._advance(msg)

    def _do_exclude(self, reason=''):
        if not reason:
            return self._payload('choose a reason first')
        r = self.items[self.i]
        M.set_excluded(self.Pa, r['id'], True, f'internal_{self.orient}', reason)
        r['status'] = 'excluded'
        self._log(r, 'excluded:' + reason)
        self._write_manifest()
        self.rebuild()
        return self._advance('excluded (for all steps and both orientations; files kept)')

    def _write_yolo(self, r, pad=0.06):
        """Optional training data for a YOLO-pose model: 2 apices + 6 internal points."""
        y = self.OUT / 'yolo_pose'
        (y / 'images').mkdir(parents=True, exist_ok=True)
        (y / 'labels').mkdir(parents=True, exist_ok=True)
        H, W = self.g.shape
        P = self.outline
        x0, y0 = P.min(0)
        x1, y1 = P.max(0)
        bw, bh = x1 - x0, y1 - y0
        x0, x1 = max(0, x0 - pad * bw), min(W - 1, x1 + pad * bw)
        y0, y1 = max(0, y0 - pad * bh), min(H - 1, y1 + pad * bh)
        kp8 = [P[0], P[self.n + 1]] + [np.asarray(p) for p in self.kpts]
        kps = ' '.join(f'{p[0] / W:.6f} {p[1] / H:.6f} 2' for p in kp8)
        shutil.copy2(self.imgs.dir / r['locality'] / r['name'], y / 'images' / f"{r['id']}{Path(r['name']).suffix}")
        (y / 'labels' / f"{r['id']}.txt").write_text(
            f'0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f} {kps}\n')
        n8 = ['apex_top', 'apex_bot'] + self.names
        flip = [n8.index(S.MIRROR[x]) for x in n8]
        (y / 'data.yaml').write_text(f'path: {y}\ntrain: images\nval: images\nkpt_shape: [8, 3]\n'
                                     f'flip_idx: {flip}\nnames:\n  0: diatom\n# keypoints: {n8}\n')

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
        if not self.items:
            return self._empty()
        return {'png': WC.png_b64(self._bg_outline()), 'bg': mode}

    def callbacks(self):
        return {'load': self._do_load, 'save': self._do_save, 'exclude': self._do_exclude, 'show': self._do_show,
                'loc': self._do_loc, 'bg': self._do_bg}


def outline_sync(paths, orient, n=N_PER_SIDE, tol=0.01):
    """Valves whose outline in 03 differs from the current outline in 02
    (the outline was corrected again after the internal points were clicked)."""
    out = Path(paths.internal(orient))
    bad = []
    for r in M.read_csv(out / 'manifest_internal.csv'):
        if r['status'] != 'done':
            continue
        f = out / r['locality'] / f"{Path(r['name']).stem}.tps"
        o = Path(paths.outline) / r['locality'] / f"{Path(r['name']).stem}.tps"
        if not (f.exists() and o.exists()):
            continue
        p68, _, _ = T.read_tps(f)
        p62, _, _ = T.read_tps(o)
        ref = p62 if str(orient).upper() == 'CW' else S.outline_cw_to_ccw(p62, n)
        if np.abs(p68[N_INTERNAL:] - ref).max() > tol:
            bad.append(r['id'])
    return bad


def session_dates(paths, orient):
    """Dates on which valves of one orientation were saved (from manifest_internal.csv)."""
    out = Path(paths.internal(orient))
    return sorted({r['saved_at'][:10] for r in M.read_csv(out / 'manifest_internal.csv')
                   if r.get('status') == 'done' and r.get('saved_at')})


def same_day_warning(paths, orient):
    """CW and CCW should be clicked on different days (independent replicates)."""
    other = 'CCW' if str(orient).upper() == 'CW' else 'CW'
    today = date.today().isoformat()
    if today in session_dates(paths, other):
        print(f'!! WARNING: {other} valves were already clicked today ({today}). Click {orient.upper()} on '
              f'another day, so that the two replicates stay independent.')
        return True
    return False


def stats(paths, orient):
    out = Path(paths.internal(orient))
    outl = M.read_csv(Path(paths.outline) / 'manifest.csv')
    mine = {r['id']: r['status'] for r in M.read_csv(out / 'manifest_internal.csv')}
    excl = M.excluded(paths)
    rows = []
    for o in outl:
        if o['status'] in ('accepted', 'corrected') or o['id'] in excl:
            rows.append({'locality': o['locality'], 'st': 'excluded' if o['id'] in excl else mine.get(o['id'], '')})
    tot = WC.stats_table(rows, 'st', {'done'}, f'=== 03 internal {str(orient).upper()}: state per locality ===')
    bad = outline_sync(paths, orient)
    if bad:
        print(f'  !! {len(bad)} valves have an outline that changed in 02 after clicking: {bad[:8]}'
              f"{' ...' if len(bad) > 8 else ''}\n     -> open them in this window and save again")
    return tot


def window_html(orient, prefix):
    orient = str(orient).upper()
    return (HTML_TEMPLATE.replace('%REASONS%', WC.reasons_options()).replace('%BG%', WC.bg_options())
            .replace('%HELP_SVG%', S.help_svg(orient)).replace('%ORIENT%', orient)
            .replace('%JS_COMMON%', WC.js_common(prefix)))


HTML_TEMPLATE = r"""
<div style="font-family:sans-serif;font-size:13px;display:flex;gap:12px;width:100%">
 <div style="flex:1 1 auto;min-width:0">
  <div style="margin-bottom:5px">
    <b style="background:#263238;color:#fff;padding:2px 8px;border-radius:3px">%ORIENT% session</b>
    <button id="iaprev">&#9664;</button><button id="ianext">&#9654;</button>
    <button id="iaundo">&#8630; Undo</button> <button id="iaclear">Clear</button>
    <button id="iasave" style="background:#1b5e20;color:#fff">&#10004; Save + next</button>
    <select id="iareason">%REASONS%</select>
    <button id="iaexc" style="background:#c62828;color:#fff">&#10006; Exclude</button>
    <label title="save although the point check failed / include an excluded valve again"><input type="checkbox" id="iaforce"> override</label>
  </div>
  <div style="margin-bottom:5px">Filter: <select id="iafilter"><option value="pending">not clicked (resume)</option>
      <option value="done">done</option><option value="excluded">excluded</option><option value="all">all</option></select>
    &nbsp; Locality: <select id="ialoc"></select>
    &nbsp; Background: <select id="iabg">%BG%</select>
    &nbsp; Points: <input id="iaptsize" type="range" min="2" max="16" value="5" style="vertical-align:middle"><span id="iapslab">5</span>
    &nbsp; <label><input type="checkbox" id="ialabels"> names</label>
    &nbsp; Zoom: <input id="iazoom" type="range" min="50" max="1000" value="160" style="vertical-align:middle"><span id="iazlab">160%</span></div>
  <div id="iastatus" style="margin:4px 0">loading...</div>
  <div style="width:100%;height:620px;overflow:auto;border:1px solid #ccc">
    <canvas id="iacanvas" style="cursor:crosshair;display:block"></canvas></div>
 </div>
 <div style="flex:0 0 300px">
  <div style="font-weight:bold;margin-bottom:4px">Points (pick one, then click in the image):</div>
  <div id="ialegend"></div>
  <div style="margin-top:10px;font-weight:bold">Click order (%ORIENT%):</div>
  <div>%HELP_SVG%</div>
  <div style="font-size:12px;color:#555;margin-top:6px">Click 1 -> 6 as in the picture. A placed point can be dragged
    (Shift + drag while points are still missing). Save checks the points: P right of the axis, L left, top above
    bottom, all inside the outline.
    Red triangles = apices of the outline.</div>
 </div>
</div>
<script>
(function(){
  %JS_COMMON%
  const cv=document.getElementById('iacanvas'), ctx=cv.getContext('2d'), st=document.getElementById('iastatus'), leg=document.getElementById('ialegend');
  let idx=0,zoom=1.6,ptsize=5,showlabels=false,kpts=[],names=[],hints=[],colors=[],img=new Image(),active=0,drag=-1,hist=[];
  let dirty=false,navWarned=false;
  function nav(fn){ if(dirty&&!navWarned){ navWarned=true;
      st.innerHTML='<b style="color:#c62828">Unsaved points on this valve - press the arrow again to discard them, or Save.</b>'; return; }
    fn(); }
  function applyZoom(){cv.style.width=(cv.width*zoom)+'px';}
  function snap(){hist.push(JSON.stringify(kpts)); if(hist.length>40)hist.shift();}
  function firstFree(){for(let j=0;j<kpts.length;j++){if(!kpts[j])return j;} return -1;}
  function redraw(){
    ctx.clearRect(0,0,cv.width,cv.height); if(img.complete) ctx.drawImage(img,0,0);
    for(let k=0;k<kpts.length;k++){const p=kpts[k]; if(!p)continue;
      ctx.beginPath();ctx.arc(p[0],p[1],ptsize,0,2*Math.PI);ctx.fillStyle=colors[k];ctx.fill();
      ctx.lineWidth=(k===active?2:1);ctx.strokeStyle=(k===active?'#000':'#333');ctx.stroke();
      ctx.fillStyle='#b71c1c';ctx.font='bold 13px sans-serif';ctx.fillText(String(k+1),p[0]-ptsize-13,p[1]+4);
      if(showlabels){ctx.fillStyle=colors[k];ctx.font='11px sans-serif';ctx.fillText(names[k],p[0]+ptsize+3,p[1]-ptsize-1);}}
    let h='';
    for(let k=0;k<kpts.length;k++){const p=kpts[k],on=(k===active);
      h+='<div data-k="'+k+'" class="ialeg" style="cursor:pointer;padding:3px 5px;margin:2px 0;border-radius:4px;border:1px solid '+(on?'#000':'#ddd')+';background:'+(on?'#f3f3f3':'#fff')+'">'
        +'<b style="color:#b71c1c">'+(k+1)+'.</b> <span style="display:inline-block;width:12px;height:12px;background:'+colors[k]+';border:1px solid #000;vertical-align:middle"></span> '
        +'<b>'+names[k]+'</b> <small style="color:#888">'+(hints[k]||'')+'</small><br><small>'
        +(p?('x='+Math.round(p[0])+', y='+Math.round(p[1])):'<i style="color:#c62828">not placed</i>')+'</small></div>';}
    leg.innerHTML=h;
    leg.querySelectorAll('.ialeg').forEach(function(e){e.onclick=function(){active=parseInt(this.getAttribute('data-k'));redraw();};});
  }
  function show(d){
    fillLoc(document.getElementById('ialoc'),d);
    if(d.show) document.getElementById('iafilter').value=d.show;
    if(d.empty){st.innerHTML=d.msg+' &nbsp; left: '+(d.remaining||0); leg.innerHTML=''; kpts=[]; cv.width=1; cv.height=1; return;}
    cv.width=d.w; cv.height=d.h; applyZoom(); idx=d.idx; kpts=d.kpts.slice(); names=d.names; hints=d.hints; colors=d.colors;
    active=Math.max(0,firstFree()); hist=[]; dirty=String(d.msg||'').startsWith('NOT SAVED'); navWarned=false;
    document.getElementById('iaforce').checked=false;
    img=new Image(); img.onload=redraw; img.src=d.png; if(d.bg) document.getElementById('iabg').value=d.bg;
    const fl=d.status; const badge=fl==='done'?'<span style="color:#2e7d32">&#10004; done</span>':fl==='excluded'?'<span style="color:#c62828">&#10006; excluded</span>':'<span style="color:#888">&#8226; not clicked</span>';
    st.innerHTML='['+(d.idx+1)+'/'+d.total+'] <b>'+d.locality+'</b> / '+d.name+' &nbsp; '+badge
      +(d.deformed==='1'?' &nbsp; <b style="color:#6a1b9a">deformed</b>':'')
      +' &nbsp; placed '+kpts.filter(Boolean).length+'/6 &nbsp; '+(d.msg||'')+' <small style="color:#999">(left:'+(d.remaining||0)+')</small>';
  }
  function toImg(e){const r=cv.getBoundingClientRect();return [(e.clientX-r.left)*(cv.width/r.width),(e.clientY-r.top)*(cv.height/r.height)];}
  cv.addEventListener('mousedown',function(e){const p=toImg(e);let best=-1,bd=1e9;
    for(let k=0;k<kpts.length;k++){if(!kpts[k])continue;const dx=kpts[k][0]-p[0],dy=kpts[k][1]-p[1],dd=dx*dx+dy*dy;if(dd<bd){bd=dd;best=k;}}
    const hit=Math.max(ptsize+8,12)/zoom;
    dirty=true; navWarned=false;
    // while points are still missing, a click places the next point (Shift+drag moves a placed one)
    if(best>=0&&bd<=hit*hit&&(firstFree()<0||e.shiftKey)){snap();drag=best;active=best;redraw();}
    else{snap();kpts[active]=[p[0],p[1]]; const nx=firstFree(); if(nx>=0)active=nx; redraw();}});
  cv.addEventListener('mousemove',function(e){if(drag<0)return;const p=toImg(e);kpts[drag]=[p[0],p[1]];redraw();});
  window.addEventListener('mouseup',function(){drag=-1;});
  document.getElementById('iaundo').onclick=function(){if(hist.length){kpts=JSON.parse(hist.pop());redraw();}};
  document.getElementById('iaclear').onclick=function(){snap();kpts=kpts.map(()=>null);active=0;redraw();};
  document.getElementById('iasave').onclick=function(){
    if(kpts.filter(Boolean).length<6){st.innerHTML='<span style="color:#c62828">Place all 6 points before saving.</span>';return;}
    call('save',[kpts,document.getElementById('iaforce').checked]).then(show);};
  document.getElementById('iaexc').onclick=function(){const r=document.getElementById('iareason').value;
    if(!r){st.innerHTML='<b style="color:#c62828">Choose a reason for the exclusion.</b>';return;} call('exclude',[r]).then(show);};
  document.getElementById('iaprev').onclick=()=>nav(()=>call('load',[Math.max(0,idx-1)]).then(show));
  document.getElementById('ianext').onclick=()=>nav(()=>call('load',[idx+1]).then(show));
  document.getElementById('iafilter').onchange=function(){call('show',[this.value]).then(show);};
  document.getElementById('ialoc').onchange=function(){call('loc',[this.value]).then(show);};
  document.getElementById('iaptsize').oninput=function(){ptsize=parseInt(this.value);document.getElementById('iapslab').textContent=this.value;redraw();};
  document.getElementById('ialabels').onchange=function(){showlabels=this.checked;redraw();};
  document.getElementById('iabg').onchange=function(){call('bg',[this.value]).then(function(d){if(d.png){img=new Image();img.onload=redraw;img.src=d.png;}});};
  const zin=document.getElementById('iazoom'),zlab=document.getElementById('iazlab');
  zin.oninput=function(){zoom=this.value/100;zlab.textContent=this.value+'%';applyZoom();};
  call('load',[0]).then(show);
})();
</script>
"""
