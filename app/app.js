'use strict';
// Path Explorer v1: three linked pictures (PCA / UMAP / t-SNE) of the same states, drawn with WebGL.
// Overview = dots; lines only for the selected paths (overlay 2D canvas). All numbers are precomputed (see src/export_app_data.py).
const VIEWS = ['pca', 'umap', 'tsne'];
const TITLES = { pca: 'PCA (first 2 directions)', umap: 'UMAP', tsne: 't-SNE' };
const STRATA = { 'math-correct': [91, 141, 239], 'math-incorrect': [0, 212, 255], 'math-truncated': [179, 136, 255],
  'physics-correct': [255, 159, 67], 'physics-incorrect': [255, 77, 109], 'physics-truncated': [255, 217, 61] };
const PALETTE = ['#ffffff', '#ffd166', '#06d6a0', '#ef476f', '#118ab2', '#c77dff', '#f8961e', '#90be6d', '#f72585', '#4cc9f0'];
const RAMPS = {
  pos: [[80, 120, 255], [0, 220, 200], [120, 240, 80], [255, 220, 40], [255, 90, 60]],
  norm: [[70, 70, 110], [130, 90, 210], [235, 95, 150], [255, 175, 65], [255, 255, 170]],
  trust: [[47, 210, 122], [200, 220, 60], [255, 170, 50], [255, 59, 59]],
};
function makeLUT(stops) {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255 * (stops.length - 1), k = Math.min(Math.floor(t), stops.length - 2), f = t - k;
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = Math.round(stops[k][c] * (1 - f) + stops[k + 1][c] * f);
  }
  return lut;
}
const REGION_COL = [[255, 90, 90], [120, 170, 255], [255, 200, 60]], KIND_COL = [[120, 200, 255], [255, 170, 60], [200, 120, 255], [120, 255, 170], [255, 80, 80], [180, 180, 180]];
const RN = ['control', 'thinking', 'final answer'], KN = ['word', 'digit', 'punctuation/symbol', 'whitespace', 'special', 'partial bytes'];
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'), vis1 = (s) => esc(s).replace(/\n/g, '↵');
const tokText = (i) => (S.disp && S.disp[i] !== undefined) ? S.disp[i] : S.tok[S.tid[i]];   // multi-byte characters split over several tokens: whole character on the last token, a small marker on the earlier ones
RAMPS.fc = RAMPS.trust; RAMPS.both = RAMPS.trust;
const LUTS = { pos: makeLUT(RAMPS.pos), norm: makeLUT(RAMPS.norm), trust: makeLUT(RAMPS.trust), repr: makeLUT([[20, 24, 34], [255, 140, 40]]) };
const REP_COL = [[95, 115, 150], [255, 140, 40]], OUTC_COL = [[47, 210, 122], [255, 77, 109], [179, 136, 255]], OUTC_N = ['correct', 'incorrect', 'truncated'];
const cssGrad = (stops) => 'linear-gradient(90deg,' + stops.map((s) => `rgb(${s[0]},${s[1]},${s[2]})`).join(',') + ')';

const S = { L: 20, meta: null, N: 0, pathOf: null, off: null, lens: null, lognorm: null, pos: {}, trust: {}, brush: null, brushCounts: null,
  pin: -1, rep: null, pinfo: null, fc: {}, hasFC: false, fcmeta: null, tid: null, region: null, kind: null, tok: null, selected: [], vis: new Uint8Array(100).fill(1), strips: [], hover: -1, mode: 'type', size: 2, alpha: 0.35, fade: false, smooth: 1, views: {} };
const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString('en-US');

// ---------------------------------------------------------------- one picture
class View {
  constructor(m, root) {
    this.m = m;
    root.innerHTML = `<div class="vh"><b>${TITLES[m]}</b><span class="info"></span></div><div class="stage"><canvas class="gl"></canvas><canvas class="top"></canvas></div>`;
    this.root = root; this.stage = root.querySelector('.stage'); this.glc = root.querySelector('.gl'); this.oc = root.querySelector('.top'); this.info = root.querySelector('.info');
    const gl = this.gl = this.glc.getContext('webgl', { alpha: false, antialias: false, premultipliedAlpha: false });
    if (!gl) { root.querySelector('.vh span').textContent = 'WebGL not available'; return; }
    const vs = `attribute vec2 a_pos;attribute vec4 a_col;uniform vec2 u_c;uniform vec2 u_s;uniform vec2 u_off;uniform float u_size;varying vec4 v_col;
      void main(){gl_Position=vec4((a_pos-u_c)*u_s+u_off,0.0,1.0);gl_PointSize=u_size;v_col=a_col;}`;
    const fs = `precision mediump float;varying vec4 v_col;uniform float u_pt;void main(){if(u_pt>0.5){float d=length(gl_PointCoord-0.5);if(d>0.5)discard;}gl_FragColor=v_col;}`;
    const mk = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const pr = this.prog = gl.createProgram(); gl.attachShader(pr, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(pr, mk(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr));
    this.aPos = gl.getAttribLocation(pr, 'a_pos'); this.aCol = gl.getAttribLocation(pr, 'a_col');
    this.uC = gl.getUniformLocation(pr, 'u_c'); this.uS = gl.getUniformLocation(pr, 'u_s'); this.uSize = gl.getUniformLocation(pr, 'u_size'); this.uOff = gl.getUniformLocation(pr, 'u_off'); this.uPt = gl.getUniformLocation(pr, 'u_pt'); this.lineBufs = new Map();
    this.posBuf = gl.createBuffer(); this.colBuf = gl.createBuffer();
    this.cx = 0; this.cy = 0; this.s = 1; this.W = 1; this.H = 1; this.dirty = true; this.cache = new Map(); this.rect = null;
    this.bindEvents();
    new ResizeObserver(() => { this.resize(); }).observe(this.stage);
  }
  resize() {
    const r = this.stage.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    this.W = Math.max(1, r.width); this.H = Math.max(1, r.height);
    for (const c of [this.glc, this.oc]) { c.width = Math.round(this.W * dpr); c.height = Math.round(this.H * dpr); }
    this.dpr = dpr; this.dirty = true;
  }
  setData() {
    const gl = this.gl, pos = S.pos[this.m];
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    this.cache.clear(); for (const b of this.lineBufs.values()) { this.gl.deleteBuffer(b.pos); this.gl.deleteBuffer(b.col); } this.lineBufs.clear(); this.buildGrid(pos); this.fit(); this.updateColors();
    const v = S.meta.layers[S.L].views[this.m];
    const fm = S.fcmeta && S.fcmeta[S.L] && S.fcmeta[S.L][this.m]; this.info.textContent = `true neighbours: median rank ${v.median_rank}; ${(v.share_rank_le10 * 100).toFixed(0)}% within the 10 nearest dots` + (fm ? ` · nearest dots: median real rank ${fm.median_rank}; ${(fm.share_le10 * 100).toFixed(0)}% within 10` : '');
  }
  fit() {
    const b = S.meta.layers[S.L].views[this.m].bounds, bx = b[1] - b[0], by = b[3] - b[2];
    this.cx = (b[0] + b[1]) / 2; this.cy = (b[2] + b[3]) / 2; this.s = Math.min(this.W / bx, this.H / by) * 0.92; this.dirty = true;
  }
  toData(px, py) { return [(px - this.W / 2) / this.s + this.cx, -(py - this.H / 2) / this.s + this.cy]; }
  toPx(x, y) { return [(x - this.cx) * this.s + this.W / 2, -(y - this.cy) * this.s + this.H / 2]; }
  buildGrid(pos) {
    const N = S.N; let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < N; i++) { const x = pos[2 * i], y = pos[2 * i + 1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    const G = 300, cw = (x1 - x0) / G + 1e-9, ch = (y1 - y0) / G + 1e-9, cnt = new Int32Array(G * G + 1), cell = new Int32Array(N);
    for (let i = 0; i < N; i++) { const c = Math.min(G - 1, ((pos[2 * i + 1] - y0) / ch) | 0) * G + Math.min(G - 1, ((pos[2 * i] - x0) / cw) | 0); cell[i] = c; cnt[c + 1]++; }
    for (let c = 0; c < G * G; c++) cnt[c + 1] += cnt[c];
    const fill = cnt.slice(0, G * G), items = new Int32Array(N); for (let i = 0; i < N; i++) items[fill[cell[i]]++] = i;
    this.grid = { x0, y0, cw, ch, G, start: cnt, items };
  }
  pick(px, py, radPx) {
    const g = this.grid, pos = S.pos[this.m]; if (!g) return -1;
    const [x, y] = this.toData(px, py), r = radPx / this.s, r2 = r * r;
    const ca = Math.max(0, ((x - r - g.x0) / g.cw) | 0), cb = Math.min(g.G - 1, ((x + r - g.x0) / g.cw) | 0), ra = Math.max(0, ((y - r - g.y0) / g.ch) | 0), rb = Math.min(g.G - 1, ((y + r - g.y0) / g.ch) | 0);
    let best = -1, bd = r2;
    for (let cy = ra; cy <= rb; cy++) for (let cx = ca; cx <= cb; cx++) { const c = cy * g.G + cx;
      for (let k = g.start[c]; k < g.start[c + 1]; k++) { const i = g.items[k]; if (!S.vis[S.pathOf[i]]) continue; const dx = pos[2 * i] - x, dy = pos[2 * i + 1] - y, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } } }
    return best;
  }
  updateColors() {
    const N = S.N, vis = S.vis, m = S.mode, pathOf = S.pathOf, off = S.off, lens = S.lens, brush = S.brush, fade = S.fade, tr = S.trust[this.m], fcv = S.fc[this.m];
    if (!this.col || this.col.length !== 4 * N) this.col = new Uint8Array(4 * N);
    const col = this.col, base = S.alpha * 255, dim = 0.06, selDim = S.selected.length > 0;
    const pc = S.meta.paths.map((p) => STRATA[p.stratum] || [200, 200, 200]);
    const lut = (m === 'fc' || m === 'both') ? LUTS.trust : (LUTS[m] || LUTS.pos);
    for (let i = 0; i < N; i++) {
      const p = pathOf[i]; let r, g, b; if (!vis[p]) { col[4 * i + 3] = 0; continue; }
      if (m === 'type') { const c = pc[p]; r = c[0]; g = c[1]; b = c[2]; }
      else if (m === 'region') { const c = REGION_COL[S.region[i]]; r = c[0]; g = c[1]; b = c[2]; }
      else if (m === 'kind') { const c = KIND_COL[S.kind[i]]; r = c[0]; g = c[1]; b = c[2]; }
      else if (m === 'rep') { const c = REP_COL[S.rep[i]]; r = c[0]; g = c[1]; b = c[2]; }
      else {
        let v; if (m === 'pos') v = Math.round(255 * (i - off[p]) / Math.max(1, lens[p] - 1)); else if (m === 'norm') v = S.lognorm[i]; else if (m === 'fc' && fcv) v = Math.min(255, Math.round(fcv[i] * 6 / 5)); else if (m === 'both' && fcv) v = Math.min(255, Math.round((tr[i] > fcv[i] ? tr[i] : fcv[i]) * 6 / 5)); else v = Math.min(255, Math.round(tr[i] * 6 / 5));
        r = lut[v * 3]; g = lut[v * 3 + 1]; b = lut[v * 3 + 2];
      }
      let a = base;
      if (fade) { const qv = fcv ? (tr[i] > fcv[i] ? tr[i] : fcv[i]) : tr[i]; a *= 1 - 0.85 * Math.min(1, qv * 6 / 5 / 255); }
      if (brush && !brush[i]) a *= dim;
      if (selDim) a *= 0.4;
      const k = 4 * i; col[k] = r; col[k + 1] = g; col[k + 2] = b; col[k + 3] = a;
    }
    const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf); gl.bufferData(gl.ARRAY_BUFFER, col, gl.DYNAMIC_DRAW); this.dirty = true;
  }
  smoothed(p) {
    const key = p + '|' + S.smooth; let a = this.cache.get(key); if (a) return a;
    const pos = S.pos[this.m], len = S.lens[p], o = S.off[p]; a = new Float32Array(2 * len);
    if (S.smooth <= 1) { for (let k = 0; k < 2 * len; k++) a[k] = pos[2 * o + k]; }
    else {
      const h = (S.smooth - 1) >> 1, cx = new Float64Array(len + 1), cy = new Float64Array(len + 1);
      for (let k = 0; k < len; k++) { cx[k + 1] = cx[k] + pos[2 * (o + k)]; cy[k + 1] = cy[k] + pos[2 * (o + k) + 1]; }
      for (let k = 0; k < len; k++) { const lo = Math.max(0, k - h), hi = Math.min(len - 1, k + h), n = hi - lo + 1; a[2 * k] = (cx[hi + 1] - cx[lo]) / n; a[2 * k + 1] = (cy[hi + 1] - cy[lo]) / n; }
    }
    this.cache.set(key, a); return a;
  }
  busy() { this.busyUntil = performance.now() + 250; clearTimeout(this.bt); this.bt = setTimeout(() => { this.dOv = true; }, 270); }
  get dirty() { return this.dGL || this.dOv; }
  set dirty(v) { if (v) { this.dGL = true; this.dOv = true; } }
  drawGL() {
    if (!this.gl || !S.N) return; this.dGL = false;
    const gl = this.gl, dpr = this.dpr; gl.viewport(0, 0, this.glc.width, this.glc.height); gl.clearColor(0.027, 0.035, 0.05, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.useProgram(this.prog);
    gl.uniform2f(this.uC, this.cx, this.cy); gl.uniform2f(this.uS, 2 * this.s / this.W, 2 * this.s / this.H); gl.uniform1f(this.uSize, S.size * dpr);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf); gl.enableVertexAttribArray(this.aPos); gl.vertexAttribPointer(this.aPos, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf); gl.enableVertexAttribArray(this.aCol); gl.vertexAttribPointer(this.aCol, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.uniform1f(this.uPt, 1); gl.uniform2f(this.uOff, 0, 0); gl.drawArrays(gl.POINTS, 0, S.N);
    this.drawPathsGL();
  }
  pathBuf(p) {   // GPU buffers of one selected path (smoothed positions + colour along the path), cached per path / smoothing
    const key = p + '|' + S.smooth + '|' + S.L; let b = this.lineBufs.get(key); if (b) return b; const gl = this.gl, a = this.smoothed(p), len = S.lens[p], lut = LUTS.pos, col = new Uint8Array(4 * len);
    for (let k = 0; k < len; k++) { const v = Math.round(255 * k / Math.max(1, len - 1)); col[4 * k] = lut[3 * v]; col[4 * k + 1] = lut[3 * v + 1]; col[4 * k + 2] = lut[3 * v + 2]; col[4 * k + 3] = 235; }
    b = { pos: gl.createBuffer(), col: gl.createBuffer(), n: len }; gl.bindBuffer(gl.ARRAY_BUFFER, b.pos); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, b.col); gl.bufferData(gl.ARRAY_BUFFER, col, gl.STATIC_DRAW);
    this.lineBufs.set(key, b); return b;
  }
  drawPathsGL() {   // the lines and dots of the selected paths are drawn by the graphics card (the 2D canvas needed seconds for raw lines)
    const gl = this.gl, dpr = this.dpr, keep = new Set(S.selected.map((p) => p + '|' + S.smooth + '|' + S.L));
    for (const [k, b] of this.lineBufs) { if (!keep.has(k)) { gl.deleteBuffer(b.pos); gl.deleteBuffer(b.col); this.lineBufs.delete(k); } }   // free the buffers of deselected paths / old smoothing / old layer
    if (!S.selected.length) return;
    const dx = 2 / this.glc.width, dy = 2 / this.glc.height;
    S.selected.forEach((p, n) => {
      const b = this.pathBuf(p), c = PALETTE[n % PALETTE.length], rgb = [parseInt(c.slice(1, 3), 16) / 255, parseInt(c.slice(3, 5), 16) / 255, parseInt(c.slice(5, 7), 16) / 255];
      gl.bindBuffer(gl.ARRAY_BUFFER, b.pos); gl.enableVertexAttribArray(this.aPos); gl.vertexAttribPointer(this.aPos, 2, gl.FLOAT, false, 0, 0);
      gl.disableVertexAttribArray(this.aCol); gl.vertexAttrib4f(this.aCol, rgb[0], rgb[1], rgb[2], 0.9); gl.uniform1f(this.uPt, 0);
      for (const [ox, oy] of (S.smooth <= 1 ? [[0, 0]] : [[0, 0], [dx, 0], [0, dy]])) { gl.uniform2f(this.uOff, ox, oy); gl.drawArrays(gl.LINE_STRIP, 0, b.n); }   // smoothed lines: three passes (~2 device pixels wide); raw lines are long jumps, one pass keeps them fast
      gl.uniform2f(this.uOff, 0, 0); gl.bindBuffer(gl.ARRAY_BUFFER, b.col); gl.enableVertexAttribArray(this.aCol); gl.vertexAttribPointer(this.aCol, 4, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.uniform1f(this.uPt, 1); gl.uniform1f(this.uSize, (S.size + 1.5) * dpr); gl.drawArrays(gl.POINTS, 0, b.n); gl.uniform1f(this.uSize, S.size * dpr);
    });
  }
  drawOverlay() {   // thin layer: first/last token of selected paths, hover ring, pin ring, box rectangle (cheap, redrawn on every mouse move)
    if (!this.gl || !S.N) return; this.dOv = false; const dpr = this.dpr;
    const ctx = this.oc.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, this.W, this.H);
    S.selected.forEach((p) => {
      const a = this.smoothed(p), len = S.lens[p]; ctx.globalAlpha = 1; ctx.lineWidth = 1.5; ctx.strokeStyle = '#fff';
      const [sx, sy] = this.toPx(a[0], a[1]); ctx.fillStyle = '#2fd27a'; ctx.beginPath(); ctx.arc(sx, sy, 5, 0, 7); ctx.fill(); ctx.stroke();
      const [ex, ey] = this.toPx(a[2 * len - 2], a[2 * len - 1]); ctx.fillStyle = '#ff3b3b'; ctx.fillRect(ex - 5, ey - 5, 10, 10); ctx.strokeRect(ex - 5, ey - 5, 10, 10);
    });
    if (S.hover >= 0) { const pos = S.pos[this.m], [x, y] = this.toPx(pos[2 * S.hover], pos[2 * S.hover + 1]); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 7, 0, 7); ctx.stroke(); }
    if (S.pin >= 0) { const pos = S.pos[this.m], [x, y] = this.toPx(pos[2 * S.pin], pos[2 * S.pin + 1]); ctx.strokeStyle = '#ffd166'; ctx.fillStyle = '#ffd166'; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(x, y, 10, 0, 7); ctx.stroke(); ctx.beginPath(); ctx.arc(x, y, 2.5, 0, 7); ctx.fill(); }
    if (this.rect) { const r = this.rect; ctx.fillStyle = 'rgba(110,168,254,0.15)'; ctx.strokeStyle = '#6ea8fe'; ctx.lineWidth = 1; ctx.fillRect(r.x0, r.y0, r.x1 - r.x0, r.y1 - r.y0); ctx.strokeRect(r.x0, r.y0, r.x1 - r.x0, r.y1 - r.y0); }
  }
  draw() { this.drawGL(); this.drawOverlay(); }
  bindEvents() {
    const c = this.oc; let mode = null, sx = 0, sy = 0, moved = false;
    const xy = (e) => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    c.addEventListener('mousedown', (e) => { if (e.button !== 0) return; [sx, sy] = xy(e); moved = false; mode = e.shiftKey ? 'pan' : 'brush'; });
    window.addEventListener('mousemove', (e) => {
      if (!mode) return; const [x, y] = xy(e); if (Math.abs(x - sx) + Math.abs(y - sy) > 4) moved = true;
      if (mode === 'pan') { this.cx -= (x - sx) / this.s; this.cy += (y - sy) / this.s; sx = x; sy = y; this.dirty = true; this.busy(); }
      else if (moved) { this.rect = { x0: Math.min(sx, x), y0: Math.min(sy, y), x1: Math.max(sx, x), y1: Math.max(sy, y) }; this.dOv = true; }
    });
    window.addEventListener('mouseup', (e) => {
      if (!mode) return; const md = mode; mode = null; const [x, y] = xy(e);
      if (md === 'brush') {
        if (moved && this.rect) { const r = this.rect; this.rect = null; setBrushFromRect(this, r); }
        else if (!moved) { const i = this.pick(x, y, 12); if (i >= 0) pinToken(i, true); }
        this.dirty = true;
      }
    });
    c.addEventListener('mousemove', (e) => { if (mode) return; const [x, y] = xy(e), i = this.pick(x, y, 8); setHover(i, e); });
    c.addEventListener('mouseleave', () => setHover(-1));
    c.addEventListener('wheel', (e) => { e.preventDefault(); const [x, y] = xy(e), [dx, dy] = this.toData(x, y), f = Math.exp(-e.deltaY * 0.0015); this.s *= f; this.cx = dx - (x - this.W / 2) / this.s; this.cy = dy + (y - this.H / 2) / this.s; this.dirty = true; this.busy(); }, { passive: false });
    c.addEventListener('dblclick', () => this.fit());
  }
}

// ---------------------------------------------------------------- shared state / interactions
function setHover(i, e) {
  if (S.hover === i && !e) return; S.hover = i; const tip = $('tip');
  if (i < 0) tip.style.display = 'none';
  else if (e) {
    const p = S.pathOf[i], pm = S.meta.paths[p], t = i - S.off[p], tr = VIEWS.map((m) => `${m}: ${Math.pow(10, S.trust[m][i] / 255 * 6).toFixed(0)}`).join(' · '), fcs = S.hasFC ? VIEWS.map((m) => `${m}: ${Math.pow(10, S.fc[m][i] / 255 * 6).toFixed(0)}`).join(' · ') : '';
    const o0 = S.off[p], a0 = Math.max(0, t - 6), b0 = Math.min(pm.length, t + 7), seg = (x, y) => { let s = ''; for (let k = x; k < y; k++) s += vis1(tokText(o0 + k)); return s; };
    const ctx = `…${seg(a0, t)}<b style="color:#6ea8fe">${seg(t, t + 1)}</b>${seg(t + 1, b0)}…`;
    tip.innerHTML = `<b>path ${p}</b> (sample ${pm.sample_id}) · ${pm.stratum}<br>token ${fmt(t)} of ${fmt(pm.length)} · ${KN[S.kind[i]]} · ${RN[S.region[i]]}<br><code>${ctx}</code><br><span style="color:#9aa5b8">avg rank of true neighbours (≈) ${tr}</span>${fcs ? '<br><span style="color:#9aa5b8">real rank of its 5 nearest dots (≈, high = strangers close) ' + fcs + '</span>' : ''}`;
    tip.style.display = 'block'; tip.style.left = Math.min(window.innerWidth - 300, e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px';
  }
  for (const m of VIEWS) S.views[m].dOv = true;
  S.ovFlag = true;
}
function setBrushFromRect(v, r) {
  const [xa, yb] = v.toData(r.x0, r.y0), [xb, ya] = v.toData(r.x1, r.y1), pos = S.pos[v.m], N = S.N, mask = new Uint8Array(N), cnt = new Int32Array(S.meta.paths.length); let n = 0;
  for (let i = 0; i < N; i++) { const x = pos[2 * i], y = pos[2 * i + 1]; if (x >= xa && x <= xb && y >= ya && y <= yb && S.vis[S.pathOf[i]]) { mask[i] = 1; cnt[S.pathOf[i]]++; n++; } }
  if (!n) { clearBrush(); return; }
  S.brush = mask; S.brushCounts = cnt; S.brushN = n; for (const m of VIEWS) S.views[m].updateColors(); renderPanels();
}
function clearBrush() { if (!S.brush) return; S.brush = null; S.brushCounts = null; for (const m of VIEWS) S.views[m].updateColors(); renderPanels(); }
function afterSelectionChange(was) { renderPanels(); for (const m of VIEWS) { if (was !== S.selected.length > 0) S.views[m].updateColors(); S.views[m].dirty = true; } updateReading(); drawStrips(); drawOverview(); }
function pinToken(i, selectPath) { const p = S.pathOf[i], was = S.selected.length > 0;
  if (S.pin === i) S.pin = -1; else { S.pin = i; if (selectPath && !S.selected.includes(p)) S.selected.push(p); }
  afterSelectionChange(was); }
function unpin() { const was = S.selected.length > 0; S.pin = -1; R.last = -2; afterSelectionChange(was); }
function togglePath(p) { const k = S.selected.indexOf(p), was = S.selected.length > 0;
  if (k >= 0) { S.selected.splice(k, 1); if (S.pin >= 0 && S.pathOf[S.pin] === p) S.pin = -1; } else { S.selected.push(p); S.pin = S.off[p]; }
  afterSelectionChange(was); }
function renderPanels() {
  const bl = $('brushList'), keepScroll = bl.scrollTop;
  if (!S.brush) { bl.className = 'muted'; bl.innerHTML = 'Drag a box in any picture. The same states light up in all three pictures.'; $('brushTitle').textContent = 'Paths in the dragged area'; }
  else {
    const idx = [...S.brushCounts.keys()].filter((p) => S.brushCounts[p] > 0).sort((a, b) => S.brushCounts[b] - S.brushCounts[a]);
    $('brushTitle').textContent = `Paths in the dragged area: ${fmt(S.brushN)} states from ${idx.length} paths`; bl.className = '';
    bl.innerHTML = idx.map((p) => { const pm = S.meta.paths[p], c = STRATA[pm.stratum] || [200, 200, 200];
      return `<div class="row ${S.selected.includes(p) ? 'sel' : ''}" data-p="${p}"><span class="sw" style="background:rgb(${c})"></span><span>path ${p} · ${pm.stratum} · ${fmt(pm.length)} tok</span><span class="muted" style="margin-left:auto">${fmt(S.brushCounts[p])} here (${(100 * S.brushCounts[p] / pm.length).toFixed(0)}%)</span></div>`; }).join('');
    bl.querySelectorAll('.row').forEach((r) => r.onclick = () => togglePath(+r.dataset.p));
    bl.scrollTop = keepScroll;
  }
  const ch = $('chips');
  if (!S.selected.length) { ch.className = 'muted'; ch.textContent = 'Click a dot, or click a path in the list.'; }
  else { ch.className = ''; ch.innerHTML = S.selected.map((p, n) => { const pm = S.meta.paths[p]; return `<span class="chip" data-p="${p}" title="${S.pinfo ? esc(S.pinfo[p].question.slice(0, 300)).replace(/"/g, '&quot;') : ''}" style="border-color:${PALETTE[n % PALETTE.length]}">path ${p} · ${pm.stratum} · ${fmt(pm.length)} tok ✕</span>`; }).join('') +
    '<div class="muted">Line colour = path; dots along the line go blue (start) → red (end); green circle = first token, red square = last token.</div>'; ch.querySelectorAll('.chip').forEach((r) => r.onclick = () => togglePath(+r.dataset.p)); }
  renderLegend(); renderTimeline(); drawOverview();
}
function renderLegend() {
  const m = S.mode, el = $('legend');
  if (m === 'type') { const cnt = {}; S.meta.paths.forEach((p) => cnt[p.stratum] = (cnt[p.stratum] || 0) + 1);
    el.innerHTML = Object.keys(STRATA).map((k) => `<div class="row" style="cursor:default"><span class="sw" style="background:rgb(${STRATA[k]})"></span>${k} <span class="muted">(${cnt[k] || 0} paths)</span></div>`).join(''); }
  else if (m === 'rep') el.innerHTML = [['not in repeated text', REP_COL[0]], ['in a repeated 8-token sequence (loops, repeated phrases)', REP_COL[1]]].map(([n, c]) => `<div class="row" style="cursor:default"><span class="sw" style="background:rgb(${c})"></span>${n}</div>`).join('') + '<div class="muted">Repeated = the same 8 tokens occur at least twice in the path. Natural repetition (formulas, restated steps) counts too. Longer paths repeat more by chance (correlation 0.89 with length), so compare paths of similar length; only path 43 is a true loop.</div>';
  else if (m === 'region' || m === 'kind') { const names = m === 'region' ? RN : KN, cols = m === 'region' ? REGION_COL : KIND_COL;
    el.innerHTML = names.map((n, k) => `<div class="row" style="cursor:default"><span class="sw" style="background:rgb(${cols[k]})"></span>${n}</div>`).join(''); }
  else { const txt = { pos: ['start of path', 'end of path'], norm: ['short original vector', 'long original vector (log scale)'], trust: ['green: the true neighbours are the nearest dots (rank 1)', 'red: the true neighbours are unrelated dots (rank ≈ 100,000)'], fc: ['green: the 5 nearest dots of this dot are also its nearest real neighbours (real rank 1)', 'red: its nearest dots are unrelated states (real rank ≈ 100,000)'], both: ['green only if the true neighbours are kept close AND no strangers are close', 'red if either direction is bad (the worse of the two)'] }[m];
    el.innerHTML = `<div class="grad" style="background:${cssGrad(RAMPS[m])}"></div><div class="muted" style="display:flex;justify-content:space-between;gap:8px"><span>${txt[0]}</span><span style="text-align:right">${txt[1]}</span></div>` + (m === 'fc' ? '<div class="muted" style="margin-top:4px">The opposite direction of the rank colouring: are the dots that LOOK close really close? Exact, from all 438,161 states, for the 5 nearest dots of each dot in this picture.</div>' : m === 'both' ? '<div class="muted" style="margin-top:4px">Per dot the worse of the two measures: neighbours lost, or strangers placed close.</div>' : m === 'trust' ? '<div class="muted" style="margin-top:4px">One direction only: green means the true neighbours were kept close. It does not show whether strangers were placed close; for UMAP about 1 green dot in 6 still sits among strangers (layer 20, 3,000 states).</div>' : ''); }
}


// ---------------------------------------------------------------- timeline strips (one block per selected path)
const TL_ROWS = [['kept t-SNE', 'tsne'], ['kept UMAP', 'umap'], ['kept PCA', 'pca']], TL_ROWS_FC = [['close t-SNE', 'tsne'], ['close UMAP', 'umap'], ['close PCA', 'pca']];
function renderTimeline() {
  const host = $('tlBody'); host.innerHTML = '';
  if (!S.selected.length) { host.className = 'muted'; host.textContent = 'Select a path (click a dot, or click a path in the list) to see its timeline here.'; S.strips = []; return; }
  host.className = '';
  S.strips = S.selected.map((p, n) => {
    const pm = S.meta.paths[p], wrap = document.createElement('div');
    wrap.innerHTML = `<div class="tlh"><span class="sw" style="background:${PALETTE[n % PALETTE.length]}"></span><b>path ${p}</b> · ${pm.stratum} · ${fmt(pm.length)} tokens</div><canvas></canvas>`;
    host.appendChild(wrap); const cv = wrap.querySelector('canvas'), st = { p, canvas: cv };
    cv.addEventListener('mousemove', (e) => { const g = st.geom; if (!g) return; const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
      if (x < g.x0 || x > g.x1) { setHover(-1); return; } const t = Math.min(g.T - 1, Math.max(0, Math.floor((x - g.x0) / (g.x1 - g.x0) * g.T))); setHover(g.o + t, e); });
    cv.addEventListener('mouseleave', () => setHover(-1));
    cv.addEventListener('click', (e) => { const g = st.geom; if (!g) return; const r = cv.getBoundingClientRect(), x = e.clientX - r.left; if (x < g.x0 || x > g.x1) return;
      pinToken(g.o + Math.min(g.T - 1, Math.max(0, Math.floor((x - g.x0) / (g.x1 - g.x0) * g.T))), false); });
    return st;
  });
  layoutStrips();
}
function layoutStrips() {
  const nrows = TL_ROWS.length + 2 + (S.hasFC ? TL_ROWS_FC.length : 0) + (S.brush ? 1 : 0), rh = 12, gap = 2, H = nrows * (rh + gap) + 4, dpr = window.devicePixelRatio || 1;
  for (const st of S.strips) {
    const cv = st.canvas, W = cv.clientWidth || 600; cv.style.height = H + 'px'; cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    const x0 = 78, x1 = W - 6, cols = Math.max(10, Math.floor(x1 - x0)), T = S.lens[st.p], o = S.off[st.p];
    st.geom = { W, H, x0, x1, cols, rh, gap, T, o, dpr }; st.rows = [];
    const bin = (k) => { const a = Math.floor(k * T / cols); return [a, Math.max(a + 1, Math.floor((k + 1) * T / cols))]; };
    const meanRow = (arr, lut, scale) => { const c = new Uint8Array(cols * 3); for (let k = 0; k < cols; k++) { const [a, b] = bin(k); let s = 0; for (let t = a; t < b; t++) s += arr[o + t];
      const v = Math.min(255, Math.round(s / (b - a) * scale)); c[3 * k] = lut[3 * v]; c[3 * k + 1] = lut[3 * v + 1]; c[3 * k + 2] = lut[3 * v + 2]; } return c; };
    for (const [lab, m] of TL_ROWS) st.rows.push({ lab, c: meanRow(S.trust[m], LUTS.trust, 6 / 5) });
    if (S.hasFC) for (const [lab, m] of TL_ROWS_FC) st.rows.push({ lab, c: meanRow(S.fc[m], LUTS.trust, 6 / 5) });
    st.rows.push({ lab: 'length', c: meanRow(S.lognorm, LUTS.norm, 1) });
    st.rows.push({ lab: 'repeat', c: meanRow(S.rep, LUTS.repr, 255) });
    if (S.brush) { const c = new Uint8Array(cols * 3); for (let k = 0; k < cols; k++) { const [a, b] = bin(k); let s = 0; for (let t = a; t < b; t++) s += S.brush[o + t]; const v = Math.round(255 * s / (b - a)); c[3 * k] = c[3 * k + 1] = c[3 * k + 2] = v; } st.rows.push({ lab: 'in box', c }); }
  }
  for (const st of S.strips) buildStripBase(st);
  drawStrips();
}
function buildStripBase(st) {
  const g = st.geom; if (!g) return; const b = st.base = st.base || document.createElement('canvas'); b.width = st.canvas.width; b.height = st.canvas.height;
  const ctx = b.getContext('2d'); ctx.setTransform(g.dpr, 0, 0, g.dpr, 0, 0); ctx.fillStyle = '#07090d'; ctx.fillRect(0, 0, g.W, g.H);
  const cw = (g.x1 - g.x0) / g.cols; ctx.font = '11px system-ui,sans-serif'; ctx.textBaseline = 'middle';
  st.rows.forEach((r, i) => { const y = 2 + i * (g.rh + g.gap); ctx.fillStyle = '#9aa5b8'; ctx.fillText(r.lab, 4, y + g.rh / 2);
    for (let k = 0; k < g.cols; k++) { ctx.fillStyle = `rgb(${r.c[3 * k]},${r.c[3 * k + 1]},${r.c[3 * k + 2]})`; ctx.fillRect(g.x0 + k * cw, y, cw + 0.6, g.rh); } });
}
function drawStrips() {   // cheap: copy the cached image and draw only the pin / hover lines
  for (const st of S.strips) {
    const g = st.geom; if (!g || !st.base) continue; const ctx = st.canvas.getContext('2d'); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(st.base, 0, 0); ctx.setTransform(g.dpr, 0, 0, g.dpr, 0, 0);
    if (S.pin >= 0 && S.pathOf[S.pin] === st.p) { const x = g.x0 + (S.pin - g.o + 0.5) / g.T * (g.x1 - g.x0); ctx.strokeStyle = '#ffd166'; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, g.H); ctx.stroke(); }
    if (S.hover >= 0 && S.pathOf[S.hover] === st.p) { const x = g.x0 + (S.hover - g.o + 0.5) / g.T * (g.x1 - g.x0); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, g.H); ctx.stroke(); }
  }
}
new ResizeObserver(() => { if (S.strips.length) layoutStrips(); }).observe(document.getElementById('tlBody'));


// ---------------------------------------------------------------- overview of the 100 paths (one circle per path; layout from path-to-path neighbour sharing)
const OV = { data: null, hover: -1, pts: [], color: 'type' };
const outcomeOf = (p) => { const s = S.meta.paths[p].stratum; return s.endsWith('truncated') ? 2 : (s.endsWith('incorrect') ? 1 : 0); };
function ovRange() { const d = OV.data.layers[S.L], logL = S.lens.map((x) => Math.log(x)), mm = (a) => [Math.min(...a), Math.max(...a)];
  return { rep: mm(S.pinfo.map((x) => x.rep_share)), length: mm(Array.from(logL)), isolation: mm(d.isolation) }; }
function ovCss(p) {
  const m = OV.color, rg = OV.rng, ramp = (v, [lo, hi], lut) => { const k = Math.round(255 * Math.min(1, Math.max(0, (v - lo) / (hi - lo || 1)))); return `rgb(${lut[3 * k]},${lut[3 * k + 1]},${lut[3 * k + 2]})`; };
  if (m === 'outcome') return `rgb(${OUTC_COL[outcomeOf(p)]})`;
  if (m === 'rep') return ramp(S.pinfo[p].rep_share, rg.rep, LUTS.repr);
  if (m === 'length') return ramp(Math.log(S.lens[p]), rg.length, LUTS.norm);
  if (m === 'isolation') return ramp(OV.data.layers[S.L].isolation[p], rg.isolation, LUTS.norm);
  const c = STRATA[S.meta.paths[p].stratum] || [200, 200, 200]; return `rgb(${c[0]},${c[1]},${c[2]})`;
}
function ovLegend() {
  const m = OV.color, el = $('ovLegend'), sw = (css, t) => `<span style="display:inline-flex;align-items:center;gap:4px;margin-right:10px"><span class="sw" style="background:${css}"></span>${t}</span>`;
  if (!OV.data || !S.pinfo) { el.innerHTML = ''; return; } OV.rng = ovRange(); const rg = OV.rng;
  if (m === 'type') el.innerHTML = Object.keys(STRATA).map((k) => sw(`rgb(${STRATA[k]})`, k)).join('');
  else if (m === 'outcome') el.innerHTML = OUTC_N.map((n, k) => sw(`rgb(${OUTC_COL[k]})`, n)).join('') + ' (truncated = cut at 16,384 tokens)';
  else { const lut = m === 'rep' ? RAMPS_REPR : RAMPS.norm, lab = { rep: [`${(100 * rg.rep[0]).toFixed(0)}% repeated`, `${(100 * rg.rep[1]).toFixed(0)}% repeated`], length: [`${fmt(Math.round(Math.exp(rg.length[0])))} tokens`, `${fmt(Math.round(Math.exp(rg.length[1])))} tokens`], isolation: [`${rg.isolation[0].toFixed(2)} (very related to other paths)`, `${rg.isolation[1].toFixed(2)} (isolated)`] }[m];
    el.innerHTML = `<span style="display:inline-flex;align-items:center;gap:8px"><span>${lab[0]}</span><span style="display:inline-block;width:160px;height:10px;border-radius:5px;background:${cssGrad(lut)}"></span><span>${lab[1]}</span></span>`; }
}
const RAMPS_REPR = [[20, 24, 34], [255, 140, 40]];
function ovLayout() {
  const cv = $('ovCanvas'), dpr = window.devicePixelRatio || 1, W = cv.clientWidth || 600, H = cv.clientHeight || 440; cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  OV.W = W; OV.H = H; OV.dpr = dpr; if (!OV.data) return; const d = OV.data.layers[S.L], xs = d.x, ys = d.y, pad = 28;
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), sc = Math.min((W - 2 * pad) / (x1 - x0 || 1), (H - 2 * pad) / (y1 - y0 || 1));
  const ox = (W - sc * (x1 - x0)) / 2, oy = (H - sc * (y1 - y0)) / 2;
  OV.pts = xs.map((x, i) => ({ i, x: ox + (x - x0) * sc, y: oy + (ys[i] - y0) * sc, r: 3 + 9 * Math.sqrt(S.lens[i] / 16384) }));
  drawOverview();
}
function drawOverview() {
  const cv = $('ovCanvas'); if (!OV.data || !OV.pts.length) return; const ctx = cv.getContext('2d'); ctx.setTransform(OV.dpr, 0, 0, OV.dpr, 0, 0); ctx.fillStyle = '#07090d'; ctx.fillRect(0, 0, OV.W, OV.H);
  const d = OV.data.layers[S.L], order = [...OV.pts].sort((a, b) => b.r - a.r), partners = OV.hover >= 0 ? d.partners[OV.hover] : [];
  if (OV.hover >= 0) { const a = OV.pts[OV.hover]; ctx.strokeStyle = '#ffffff55'; ctx.lineWidth = 1.2; for (const q of partners) { const b = OV.pts[q]; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); } }
  for (const o of order) {
    const pm = S.meta.paths[o.i]; let a = 0.85;
    if (!S.vis[o.i]) a = 0.06; else if (S.brush) a = 0.12 + 0.88 * Math.min(1, S.brushCounts[o.i] / pm.length);
    ctx.globalAlpha = a; ctx.fillStyle = ovCss(o.i); ctx.beginPath(); ctx.arc(o.x, o.y, o.r, 0, 7); ctx.fill();
  }
  ctx.globalAlpha = 1; ctx.lineWidth = 2;
  ctx.setLineDash([4, 3]); ctx.strokeStyle = '#ff6b6b'; ctx.font = '11px system-ui,sans-serif'; ctx.textAlign = 'center'; ctx.fillStyle = '#ff9a9a'; for (const p of d.outliers) { const o = OV.pts[p]; if (!S.vis[p]) continue; ctx.beginPath(); ctx.arc(o.x, o.y, o.r + 5, 0, 7); ctx.stroke(); ctx.fillText('#' + p + ' outlier', o.x, o.y + o.r + 16); } ctx.setLineDash([]); ctx.lineWidth = 2;
  S.selected.forEach((p, n) => { const o = OV.pts[p]; ctx.strokeStyle = PALETTE[n % PALETTE.length]; ctx.beginPath(); ctx.arc(o.x, o.y, o.r + 3, 0, 7); ctx.stroke(); });
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 2;
  if (S.hover >= 0) { const o = OV.pts[S.pathOf[S.hover]]; ctx.beginPath(); ctx.arc(o.x, o.y, o.r + 6, 0, 7); ctx.stroke(); }
  if (OV.hover >= 0) { ctx.lineWidth = 1.5; for (const p of [OV.hover, ...partners]) { const o = OV.pts[p]; ctx.strokeStyle = p === OV.hover ? '#fff' : '#ffffffaa'; ctx.beginPath(); ctx.arc(o.x, o.y, o.r + 2, 0, 7); ctx.stroke(); }
    ctx.fillStyle = '#e6e9ef'; ctx.font = '11px system-ui,sans-serif'; ctx.textAlign = 'center'; for (const p of [OV.hover, ...partners]) { const o = OV.pts[p]; ctx.fillText('#' + p, o.x, o.y - o.r - 6); } }
}
function ovBind() {
  const cv = $('ovCanvas'), find = (e) => { const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let best = -1, bd = 1e9;
    for (const o of OV.pts) { const d = Math.hypot(o.x - x, o.y - y); if (S.vis[o.i] && d < o.r + 5 && d < bd) { bd = d; best = o.i; } } return best; };
  cv.addEventListener('mousemove', (e) => { const p = find(e), tip = $('tip'); if (p !== OV.hover) { OV.hover = p; drawOverview(); }
    if (p < 0) { tip.style.display = 'none'; return; } const pm = S.meta.paths[p], d = OV.data.layers[S.L];
    const part = d.partners[p].map((q, k) => `#${q} (${S.meta.paths[q].stratum}, ${Math.pow(2, d.partner_enrichment[p][k]).toFixed(0)}× chance)`).join('<br>'), pi = S.pinfo[p], outl = d.outliers.includes(p);
    tip.innerHTML = `<b>path ${p}</b> (sample ${pm.sample_id}) · ${pm.stratum}${outl ? ' · <span style="color:#ff6b6b">OUTLIER</span>' : ''}<br>${fmt(pm.length)} tokens · ${(100 * pi.rep_share).toFixed(0)}% of its tokens are repeated text<br>gold ${esc(pi.gold)} · ${pi.parsed && pi.parsed !== 'None' ? 'the model answered ' + esc(pi.parsed) : 'no final answer (cut off)'}<br>isolation ${d.isolation[p].toFixed(2)} (0 = very related to other paths, 1 = unrelated) · ${(100 * d.own_share[p]).toFixed(0)}% of its neighbours lie in itself (grows with length)<br><span style="color:#9aa5b8">${esc(pi.question.slice(0, 170))}…</span><br><span style="color:#9aa5b8">most related paths:</span><br>${part}`;
    tip.style.display = 'block'; tip.style.left = Math.min(window.innerWidth - 300, e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px'; });
  cv.addEventListener('mouseleave', () => { OV.hover = -1; $('tip').style.display = 'none'; drawOverview(); });
  cv.addEventListener('click', (e) => { const p = find(e); if (p >= 0) togglePath(p); });
  new ResizeObserver(() => ovLayout()).observe(cv);
}


// ---------------------------------------------------------------- filters (show / hide path types)
const QUICK = { 'All': () => true, 'Math only': (s) => s.startsWith('math'), 'Physics only': (s) => s.startsWith('physics'), 'Correct only': (s) => s.endsWith('-correct'),
  'Incorrect only': (s) => s.endsWith('-incorrect'), 'Truncated only': (s) => s.endsWith('-truncated') };
function buildFilters() {
  const host = $('filters'), cnt = {}; S.meta.paths.forEach((p) => cnt[p.stratum] = (cnt[p.stratum] || 0) + 1);
  host.innerHTML = '<span class="muted">Show paths:</span>' + Object.keys(STRATA).map((k) => `<label><input type="checkbox" class="fcb" data-s="${k}" checked><span class="sw" style="background:rgb(${STRATA[k]})"></span>${k} (${cnt[k] || 0})</label>`).join('') +
    Object.keys(QUICK).map((q) => `<button class="fq" data-q="${q}">${q}</button>`).join('') + '<span class="muted" id="fcount"></span>';
  host.querySelectorAll('.fcb').forEach((c) => c.onchange = applyFilter);
  host.querySelectorAll('.fq').forEach((b) => b.onclick = () => { host.querySelectorAll('.fcb').forEach((c) => c.checked = QUICK[b.dataset.q](c.dataset.s)); applyFilter(); });
  applyFilter();
}
function applyFilter() {
  const on = new Set([...document.querySelectorAll('.fcb')].filter((c) => c.checked).map((c) => c.dataset.s));
  let np = 0, ns = 0; S.meta.paths.forEach((p, i) => { S.vis[i] = on.has(p.stratum) ? 1 : 0; if (S.vis[i]) { np++; ns += p.length; } });
  $('fcount').textContent = `showing ${np} of ${S.meta.paths.length} paths (${fmt(ns)} states)`;
  S.selected = S.selected.filter((p) => S.vis[p]); if (S.pin >= 0 && !S.vis[S.pathOf[S.pin]]) { S.pin = -1; R.last = -2; }
  if (S.brush) { const cnt = new Int32Array(S.meta.paths.length); let n = 0; for (let i = 0; i < S.N; i++) if (S.brush[i]) { if (S.vis[S.pathOf[i]]) { cnt[S.pathOf[i]]++; n++; } else S.brush[i] = 0; }
    if (!n) { S.brush = null; S.brushCounts = null; } else { S.brushCounts = cnt; S.brushN = n; } }
  S.hover = -1; $('tip').style.display = 'none';
  if (S.pos.pca) for (const m of VIEWS) S.views[m].updateColors();
  renderPanels();
}


// ---------------------------------------------------------------- reading panel (text around the token you point at)
const R = { p: -1, start: 0, end: 0, spans: [], cur: null, last: -2, noScroll: false };
function updateReading() {
  const i = S.pin >= 0 ? S.pin : S.hover; if (i < 0 || !S.tok || i === R.last) return; R.last = i; const p = S.pathOf[i], o = S.off[p], t = i - o, T = S.lens[p], host = $('reading');
  if (p !== R.p || (t < R.start + 25 && R.start > 0) || (t > R.end - 25 && R.end < T)) {
    R.p = p; R.start = Math.max(0, t - 250); R.end = Math.min(T, t + 250); let html = '';
    for (let k = R.start; k < R.end; k++) html += `<span class="tk" data-i="${o + k}">${vis1(tokText(o + k)).replace(/↵/g, '↵\n')}</span>`;
    host.className = ''; host.innerHTML = html; R.spans = host.querySelectorAll('.tk'); R.cur = null;
  }
  const pm = S.meta.paths[p]; $('readTitle').textContent = `${S.pin >= 0 ? 'Text around the PINNED token' : 'Text around the token you point at'}: path ${p} · ${pm.stratum} · token ${fmt(t)} of ${fmt(T)} · ${RN[S.region[i]]}`;
  const pi = S.pinfo && S.pinfo[p]; $('readQ').innerHTML = pi ? `<b>Question</b> (gold answer ${esc(pi.gold)} · ${pi.parsed && pi.parsed !== 'None' ? 'the model answered ' + esc(pi.parsed) : 'no final answer (cut off)'} · ${(100 * pi.rep_share).toFixed(0)}% of this path is repeated text): ${esc(pi.question.slice(0, 500))}${pi.question.length > 500 ? '…' : ''}` : '';
  if (R.cur) R.cur.classList.remove('cur'); R.cur = R.spans[t - R.start]; if (R.cur) { R.cur.classList.add('cur'); if (!R.noScroll) host.scrollTop = Math.max(0, R.cur.offsetTop - host.clientHeight / 2); } R.noScroll = false;
}
$('reading').addEventListener('click', (e) => { const s = e.target.closest('.tk'); if (s) { $('tip').style.display = 'none'; R.noScroll = true; pinToken(+s.dataset.i, false); } });

// ---------------------------------------------------------------- loading
async function getBuf(url) { const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status); return r.arrayBuffer(); }
async function loadLayer(L) {
  $('loading').style.display = 'flex'; S.L = L; S.brush = null; S.brushCounts = null; S.selected = []; S.hover = -1;
  const d = `data/L${L}/`;
  S.lognorm = new Uint8Array(await getBuf(d + 'lognorm.u8'));
  for (const m of VIEWS) { S.pos[m] = new Float32Array(await getBuf(d + m + '.f32')); S.trust[m] = new Uint8Array(await getBuf(d + 'trust_' + m + '.u8')); }
  S.hasFC = false; S.fc = {};
  try { for (const m of VIEWS) { const r = await fetch(d + 'fc_' + m + '.u8'); if (!r.ok) throw new Error('no fc'); S.fc[m] = new Uint8Array(await r.arrayBuffer()); } S.hasFC = true; } catch (e) { S.fc = {}; S.hasFC = false; }
  for (const o of document.querySelectorAll('#mode option')) if (o.value === 'fc' || o.value === 'both') o.disabled = !S.hasFC;
  if (!S.hasFC && (S.mode === 'fc' || S.mode === 'both')) { $('mode').value = 'type'; S.mode = 'type'; }
  for (const m of VIEWS) S.views[m].setData();
  ovLegend(); ovLayout(); renderPanels(); $('loading').style.display = 'none';
}
async function init() {
  S.meta = await (await fetch('data/meta.json')).json(); S.N = S.meta.n_states; S.pathOf = new Uint8Array(await getBuf('data/path_of.u8'));
  S.off = Int32Array.from(S.meta.paths.map((p) => p.offset)); S.lens = Int32Array.from(S.meta.paths.map((p) => p.length));
  const root = $('views'); for (const m of VIEWS) { const d = document.createElement('div'); d.className = 'view'; root.appendChild(d); S.views[m] = new View(m, d); S.views[m].resize(); }
  const rd = () => { S.size = +$('size').value; S.alpha = +$('alpha').value; S.smooth = +$('smooth').value; S.fade = $('fade').checked; S.mode = $('mode').value;
    $('sizev').textContent = S.size; $('alphav').textContent = S.alpha; $('smoothv').textContent = S.smooth; };
  let pend = false; const recolor = () => { if (pend) return; pend = true; requestAnimationFrame(() => { pend = false; for (const m of VIEWS) S.views[m].updateColors(); renderLegend(); }); };
  $('mode').onchange = () => { rd(); recolor(); }; $('alpha').oninput = () => { rd(); recolor(); }; $('fade').onchange = () => { rd(); recolor(); };
  $('size').oninput = () => { rd(); for (const m of VIEWS) S.views[m].dirty = true; };
  $('smooth').oninput = () => { rd(); for (const m of VIEWS) S.views[m].dirty = true; };
  $('layer').onchange = () => loadLayer(+$('layer').value); $('clearBrush').onclick = clearBrush; $('unpin').onclick = unpin;
  $('clearPaths').onclick = () => { S.selected = []; renderPanels(); for (const m of VIEWS) S.views[m].updateColors(); };
  $('resetViews').onclick = () => { for (const m of VIEWS) S.views[m].fit(); };
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape') { if (S.brush) clearBrush(); else if (S.pin >= 0) unpin(); } });
  S.tid = new Uint32Array(await getBuf('data/token_id.u32')); S.region = new Uint8Array(await getBuf('data/region.u8')); S.kind = new Uint8Array(await getBuf('data/kind.u8')); S.rep = new Uint8Array(await getBuf('data/rep.u8')); S.pinfo = await (await fetch('data/pathinfo.json')).json(); S.tok = await (await fetch('data/tokens.json')).json(); S.disp = await (await fetch('data/token_display.json')).json();
  try { S.fcmeta = await (await fetch('data/fc_meta.json')).json(); } catch (e) { S.fcmeta = null; }
  OV.data = await (await fetch('data/overview.json')).json(); ovBind(); $('ovColor').onchange = () => { OV.color = $('ovColor').value; ovLegend(); drawOverview(); }; buildFilters();
  rd(); await loadLayer(+$('layer').value);
  (function loop() { for (const m of VIEWS) { const v = S.views[m]; if (v.dGL) v.drawGL(); if (v.dOv) v.drawOverlay(); }
    if (S.ovFlag) { S.ovFlag = false; if (S.strips.length) drawStrips(); drawOverview(); updateReading(); } requestAnimationFrame(loop); })();
}
init().catch((e) => { document.body.insertAdjacentHTML('afterbegin', `<pre style="color:#f66;padding:12px">Failed: ${e.message}</pre>`); console.error(e); });
