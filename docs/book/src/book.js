{
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const store = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
};
const PRINT = document.body.classList.contains('print');

/* ---------------- reading mode ---------------- */
function setMode(m) {
  document.body.classList.toggle('m-new', m === 'new');
  document.body.classList.toggle('m-pro', m === 'pro');
  $$('[data-mode]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mode === m)));
  store.set('hcbook-mode', m);
}
const modal = $('#modeModal');
let mode = window.__BOOK_MODE__ || store.get('hcbook-mode');
if (mode !== 'new' && mode !== 'pro') { mode = 'new'; if (!PRINT && modal) modal.classList.add('open'); }
setMode(mode);
$$('[data-mode]').forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));
$$('[data-pick]').forEach(b => b.addEventListener('click', () => { setMode(b.dataset.pick); modal.classList.remove('open'); }));
$$('[data-open-mode]').forEach(b => b.addEventListener('click', () => modal.classList.add('open')));
document.addEventListener('keydown', e => { if (e.key === 'Escape') { modal && modal.classList.remove('open'); document.body.classList.remove('toc-open'); } });

/* ---------------- router ---------------- */
const chapters = $$('section.chapter');
const tocLinks = $$('nav.toc a[data-ch]');
function show(hash, scroll) {
  let id = (hash || '').replace(/^#/, '');
  let target = id ? document.getElementById(id) : null;
  let ch = target ? (target.classList.contains('chapter') ? target : target.closest('section.chapter')) : null;
  if (!ch) { ch = chapters[0]; target = null; }
  chapters.forEach(c => c.classList.toggle('show', c === ch));
  tocLinks.forEach(a => a.classList.toggle('on', a.dataset.ch === ch.id));
  $$('nav.toc .sub').forEach(s => s.hidden = s.dataset.for !== ch.id);
  document.title = (ch.dataset.title ? ch.dataset.title + ' · ' : '') + 'The Care Risk Platform, Explained';
  if (scroll !== false) {
    if (target && target !== ch) setTimeout(() => target.scrollIntoView(), 30);
    else window.scrollTo(0, 0);
  }
  document.body.classList.remove('toc-open');
  ch.querySelectorAll('.widget[data-w]').forEach(initWidget);
}

$('.menu-btn') && $('.menu-btn').addEventListener('click', () => document.body.classList.toggle('toc-open'));
document.addEventListener('click', e => {
  const g = e.target.closest('[data-go]');
  if (g) { location.hash = g.dataset.go; }
});
document.addEventListener('keydown', e => {
  const g = e.target.closest && e.target.closest('[data-go]');
  if (g && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); location.hash = g.dataset.go; }
});

/* section highlighting in the sub-TOC */
if (!PRINT && 'IntersectionObserver' in window) {
  const io = new IntersectionObserver(es => {
    es.forEach(en => {
      if (en.isIntersecting) {
        $$('nav.toc .sub a').forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + en.target.id));
      }
    });
  }, { rootMargin: '-80px 0px -70% 0px' });
  $$('section.chapter h2[id]').forEach(h => io.observe(h));
}

/* ---------------- copy buttons ---------------- */
document.addEventListener('click', e => {
  const b = e.target.closest('button.copy');
  if (!b) return;
  const pre = b.closest('.code').querySelector('pre');
  const txt = [...pre.querySelectorAll('.l')].map(l => l.textContent).join('\n');
  navigator.clipboard.writeText(txt).then(() => { b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy', 1400); })
    .catch(() => { b.textContent = 'Select and copy'; });
});

/* ---------------- helpers ---------------- */
const NS = 'http://www.w3.org/2000/svg';
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const sig = x => 1 / (1 + Math.exp(-x));
const fmt = (x, d = 2) => Number(x).toFixed(d);
function rng(seed) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
function randn(r) { let u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
function svgEl(w, h) { return `<svg viewBox="0 0 ${w} ${h}" role="img" xmlns="${NS}">`; }
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const C = { blue: '#5b6cf0', teal: '#4fc1c6', yel: '#f7e463', red: '#e8452c', org: '#f39a3c', ink: '#eef1fb', ink2: '#b3bbdc', ink3: '#8590bd', line: '#2a3a75', p2: '#172557', deep: '#070e26' };

const W = {};
function initWidget(el) {
  if (el.dataset.ready) return;
  el.dataset.ready = '1';
  const f = W[el.dataset.w];
  if (f) { try { f(el); } catch (err) { el.insertAdjacentHTML('beforeend', '<p class="mono">This demo could not start: ' + esc(err.message) + '</p>'); } }
}
function head(el, t, d) { el.insertAdjacentHTML('afterbegin', `<p class="wt">${t}</p><p class="wd">${d}</p>`); }

/* ===== 1. sigmoid: frailty -> chance of each condition (values from generate_raw.py) ===== */
W.sigmoid = el => {
  const base = { 'Diabetes': -1.6, 'Chronic lung disease': -2.0, 'Heart failure': -2.6, 'Kidney disease': -2.8, 'Cancer': -3.0, 'Stroke': -3.0, 'Heart attack': -3.2, 'Dementia': -3.6, 'HIV/AIDS': -5.0 };
  head(el, 'Play with frailty', 'Each synthetic member gets a hidden frailty score. The generator turns it into a chance of having each condition with <code>sigmoid(base + 0.9 × frailty)</code>. Drag the slider and watch the chances move together.');
  el.insertAdjacentHTML('beforeend', `<label for="fr">Frailty: <b id="frv">0.0</b> (0 is an average member, +2 is very frail)</label><input id="fr" type="range" min="-2" max="3" step="0.1" value="0"><div class="bars"></div>`);
  const bars = $('.bars', el), s = $('#fr', el), v = $('#frv', el);
  const draw = () => {
    const f = +s.value; v.textContent = fmt(f, 1);
    bars.innerHTML = Object.entries(base).map(([k, b]) => {
      const p = sig(b + 0.9 * f) * 100;
      return `<div style="display:grid;grid-template-columns:minmax(0,11em) minmax(0,1fr) 4em;gap:10px;align-items:center;margin:6px 0;font-size:14px"><span>${k}</span><div style="background:${C.deep};border-radius:6px;height:16px"><div style="width:${p}%;height:16px;border-radius:6px;background:linear-gradient(90deg,${C.teal},${C.yel})"></div></div><b style="font-family:var(--mono);font-size:13px">${fmt(p, 1)}%</b></div>`;
    }).join('');
  };
  s.addEventListener('input', draw); draw();
};

/* ===== 2. timeline: index date, lookback and outcome windows ===== */
W.timeline = el => {
  head(el, 'Move the prediction date', 'Features may only use claims <b>before</b> the index date (blue window, 12 months). Labels come from the 90 days <b>after</b> it (yellow). Turn on "leaky" to see the classic mistake: the model gets to peek at the future.');
  el.insertAdjacentHTML('beforeend', `<label for="tl">Index date: <b id="tlv"></b></label><input id="tl" type="range" min="12" max="24" step="1" value="24"><div class="ctrls"><button class="btn" id="lk" aria-pressed="false">Leaky mode: off</button></div><div class="svgbox"></div><div class="stat"></div>`);
  const r = rng(7);
  const ev = []; for (let i = 0; i < 46; i++) ev.push({ m: r() * 27, t: ['OP', 'OP', 'OP', 'ED', 'IP'][Math.floor(r() * 5)], y: Math.floor(r() * 3) });
  const months = ['Jul 24', 'Oct 24', 'Jan 25', 'Apr 25', 'Jul 25', 'Oct 25', 'Jan 26', 'Apr 26', 'Jul 26', 'Oct 26'];
  let leaky = false;
  const s = $('#tl', el), box = $('.svgbox', el), st = $('.stat', el);
  const draw = () => {
    const idx = +s.value, Wd = 900, H = 210, x = m => 30 + m / 27 * (Wd - 60);
    const date = new Date(2024, 6 + idx, 1);
    $('#tlv', el).textContent = date.toLocaleDateString('en-GB', { month: 'short', year: 'numeric' });
    const lb0 = idx - 12, lb1 = leaky ? idx + 3 : idx;
    let o = svgEl(Wd, H);
    o += `<rect x="${x(lb0)}" y="20" width="${x(lb1) - x(lb0)}" height="130" rx="10" fill="${C.blue}" opacity=".28"/>`;
    o += `<rect x="${x(idx)}" y="20" width="${x(idx + 3) - x(idx)}" height="130" rx="10" fill="${C.yel}" opacity="${leaky ? .45 : .25}"/>`;
    o += `<line x1="${x(idx)}" x2="${x(idx)}" y1="10" y2="160" stroke="${C.yel}" stroke-width="3"/>`;
    o += `<text x="${x(idx) + 6}" y="16" class="t-s" style="fill:${C.yel}">index date</text>`;
    o += `<line x1="30" x2="${Wd - 30}" y1="170" y2="170" stroke="${C.ink3}"/>`;
    months.forEach((mm, i) => { o += `<text x="${x(i * 3)}" y="192" class="t-s" text-anchor="middle">${mm}</text>`; });
    let nf = 0, nl = 0;
    ev.forEach(e => {
      const inF = e.m >= lb0 && e.m < lb1, inL = e.m >= idx && e.m < idx + 3;
      if (inF) nf++; if (inL && e.t !== 'OP') nl++;
      const col = e.t === 'IP' ? C.red : e.t === 'ED' ? C.org : C.teal;
      o += `<circle cx="${x(e.m)}" cy="${50 + e.y * 38}" r="${e.t === 'IP' ? 9 : 7}" fill="${col}" opacity="${inF || inL ? 1 : .3}"/>`;
    });
    o += `<text x="40" y="38" class="t-s">● outpatient</text><text x="140" y="38" class="t-s" style="fill:${C.org}">● ER visit</text><text x="230" y="38" class="t-s" style="fill:${C.red}">● hospital stay</text></svg>`;
    box.innerHTML = o;
    st.innerHTML = `<div><b>${nf}</b><span>claims used as features</span></div><div><b>${nl}</b><span>ER/hospital events in the label window</span></div><div><b class="${leaky ? '' : ''}" style="color:${leaky ? C.red : '#8ff0bf'}">${leaky ? 'Leaking' : 'Safe'}</b><span>${leaky ? 'features overlap the future' : 'no future data in features'}</span></div>`;
  };
  $('#lk', el).addEventListener('click', e => { leaky = !leaky; e.target.textContent = 'Leaky mode: ' + (leaky ? 'on' : 'off'); e.target.setAttribute('aria-pressed', leaky); draw(); });
  s.addEventListener('input', draw); draw();
};

/* ===== 3. gradient boosting in one dimension ===== */
W.boost = el => {
  head(el, 'Watch boosting learn', 'The dots are noisy data. Each round adds one tiny tree (a single split, a "stump") fitted to what the model still gets wrong, scaled by the learning rate. Press "Add a tree" and watch the red line bend toward the data.');
  el.insertAdjacentHTML('beforeend', `<div class="ctrls"><button class="btn primary" id="add">Add a tree</button><button class="btn" id="add10">Add 10</button><button class="btn" id="rs">Start over</button></div><label for="lr">Learning rate: <b id="lrv">0.3</b></label><input id="lr" type="range" min="0.05" max="1" step="0.05" value="0.3"><div class="svgbox"></div><div class="stat"></div>`);
  const r = rng(3), N = 60, xs = [], ys = [];
  for (let i = 0; i < N; i++) { const x = i / (N - 1); xs.push(x); ys.push(Math.sin(x * 6) * 0.8 + x * 0.6 + randn(r) * 0.18); }
  let pred, trees;
  const reset = () => { const m = ys.reduce((a, b) => a + b) / N; pred = xs.map(() => m); trees = 0; };
  const step = () => {
    const lr = +$('#lr', el).value, res = ys.map((y, i) => y - pred[i]);
    let best = null;
    for (let k = 1; k < N; k++) {
      const L = res.slice(0, k), R = res.slice(k);
      const ml = L.reduce((a, b) => a + b) / L.length, mr = R.reduce((a, b) => a + b) / R.length;
      const sse = L.reduce((a, b) => a + (b - ml) ** 2, 0) + R.reduce((a, b) => a + (b - mr) ** 2, 0);
      if (!best || sse < best.sse) best = { k, ml, mr, sse };
    }
    pred = pred.map((p, i) => p + lr * (i < best.k ? best.ml : best.mr)); trees++;
  };
  const draw = () => {
    $('#lrv', el).textContent = $('#lr', el).value;
    const Wd = 760, H = 300, X = x => 30 + x * (Wd - 60), Y = y => H / 2 - y * 95;
    let o = svgEl(Wd, H) + `<line x1="30" x2="${Wd - 30}" y1="${Y(0)}" y2="${Y(0)}" stroke="${C.line}"/>`;
    xs.forEach((x, i) => { o += `<line x1="${X(x)}" x2="${X(x)}" y1="${Y(ys[i])}" y2="${Y(pred[i])}" stroke="${C.ink3}" stroke-dasharray="2 3"/>`; });
    xs.forEach((x, i) => { o += `<circle cx="${X(x)}" cy="${Y(ys[i])}" r="4.5" fill="${C.teal}"/>`; });
    o += `<polyline points="${xs.map((x, i) => X(x) + ',' + Y(pred[i])).join(' ')}" fill="none" stroke="${C.red}" stroke-width="3"/></svg>`;
    $('.svgbox', el).innerHTML = o;
    const mse = ys.reduce((a, y, i) => a + (y - pred[i]) ** 2, 0) / N;
    $('.stat', el).innerHTML = `<div><b>${trees}</b><span>trees so far</span></div><div><b>${fmt(mse, 3)}</b><span>mean squared error</span></div><div><span>dashed lines are the residuals the next tree will try to fix</span></div>`;
  };
  $('#add', el).onclick = () => { step(); draw(); };
  $('#add10', el).onclick = () => { for (let i = 0; i < 10; i++) step(); draw(); };
  $('#rs', el).onclick = () => { reset(); draw(); };
  $('#lr', el).oninput = draw;
  reset(); draw();
};

/* ===== 4. threshold, confusion matrix and ROC ===== */
W.threshold = el => {
  head(el, 'Pick an outreach threshold', '1,000 imaginary members, 50 of whom (5%) will really be admitted. The model gives each a risk score. Members above the threshold get a call from a care manager. Drag the threshold and watch the trade-off.');
  el.insertAdjacentHTML('beforeend', `<label for="th">Threshold: <b id="thv"></b></label><input id="th" type="range" min="0.01" max="0.6" step="0.005" value="0.12"><div class="row2"><div class="svgbox"></div><div class="cm"></div></div>`);
  const r = rng(11), pts = [];
  for (let i = 0; i < 1000; i++) { const y = i < 50 ? 1 : 0; pts.push({ y, p: sig(-3.1 + (y ? 1.6 : 0) + randn(r) * 0.95) }); }
  const P = 50, Nn = 950;
  const sorted = [...pts].sort((a, b) => b.p - a.p);
  const roc = [[0, 0]]; let tp = 0, fp = 0;
  sorted.forEach(q => { q.y ? tp++ : fp++; roc.push([fp / Nn, tp / P]); });
  let auc = 0; for (let i = 1; i < roc.length; i++) auc += (roc[i][0] - roc[i - 1][0]) * (roc[i][1] + roc[i - 1][1]) / 2;
  const draw = () => {
    const t = +$('#th', el).value; $('#thv', el).textContent = fmt(t, 3);
    let TP = 0, FP = 0, FN = 0, TN = 0;
    pts.forEach(q => { const hit = q.p >= t; if (hit && q.y) TP++; else if (hit) FP++; else if (q.y) FN++; else TN++; });
    const S = 300, X = v => 40 + v * (S - 60), Y = v => S - 30 - v * (S - 60);
    let o = svgEl(S, S) + `<rect x="40" y="30" width="${S - 60}" height="${S - 60}" fill="none" stroke="${C.line}"/>`;
    o += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="${C.ink3}" stroke-dasharray="4 4"/>`;
    o += `<polyline points="${roc.filter((_, i) => i % 5 === 0 || i === roc.length - 1).map(([a, b]) => X(a) + ',' + Y(b)).join(' ')}" fill="none" stroke="${C.teal}" stroke-width="3"/>`;
    o += `<circle cx="${X(FP / Nn)}" cy="${Y(TP / P)}" r="8" fill="${C.yel}" stroke="#000"/>`;
    o += `<text x="${S / 2 + 10}" y="${S - 6}" class="t-s" text-anchor="middle">false positive rate</text><text x="14" y="${S / 2}" class="t-s" transform="rotate(-90 14 ${S / 2})" text-anchor="middle">true positive rate (recall)</text>`;
    o += `<text x="${X(.55)}" y="${Y(.18)}" class="t-h">AUROC ${fmt(auc, 2)}</text></svg>`;
    $('.svgbox', el).innerHTML = o;
    const prec = TP / Math.max(1, TP + FP), rec = TP / P;
    const cell = (n, l, c) => `<div style="background:${c};border-radius:12px;padding:12px;text-align:center"><b style="font:800 26px var(--disp);color:#fff">${n}</b><div style="font-size:12.5px;color:#e8ecff">${l}</div></div>`;
    $('.cm', el).innerHTML = `<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">${cell(TP, 'called, and would be admitted (true positive)', '#1d6b55')}${cell(FP, 'called, but fine (false positive)', '#6b4b16')}${cell(FN, 'missed (false negative)', '#7a2a22')}${cell(TN, 'left alone, fine (true negative)', '#24326e')}</div>
      <div class="stat"><div><b>${TP + FP}</b><span>calls to make</span></div><div><b>${fmt(prec * 100, 0)}%</b><span>precision: calls that mattered</span></div><div><b>${fmt(rec * 100, 0)}%</b><span>recall: admissions caught</span></div></div>`;
  };
  $('#th', el).oninput = draw; draw();
};

/* ===== 5. calibration ===== */
W.calib = el => {
  head(el, 'Raw scores versus calibrated probabilities', 'A model can rank members well and still be over-confident. The diagonal is perfect calibration: of members given 30%, 30% really have the event. Switch between the raw model and the same model after Platt scaling.');
  el.insertAdjacentHTML('beforeend', `<div class="ctrls"><div class="seg" role="group" aria-label="Model output"><button aria-pressed="true" data-c="raw">Raw scores</button><button aria-pressed="false" data-c="cal">After Platt scaling</button></div></div><div class="svgbox"></div><p class="wd" id="calnote"></p>`);
  const raw = [[.03, .01], [.07, .02], [.12, .04], [.18, .06], [.25, .09], [.33, .13], [.42, .19], [.52, .27], [.64, .38], [.8, .55]];
  const cal = raw.map(([, o], i) => [o + (i % 2 ? .01 : -.008), o]);
  let which = 'raw';
  const draw = () => {
    const S = 330, X = v => 40 + v * (S - 60), Y = v => S - 30 - v * (S - 60), d = which === 'raw' ? raw : cal;
    let o = svgEl(S, S) + `<rect x="40" y="30" width="${S - 60}" height="${S - 60}" fill="none" stroke="${C.line}"/><line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="${C.ink3}" stroke-dasharray="4 4"/>`;
    o += `<polyline points="${d.map(([p, q]) => X(p) + ',' + Y(q)).join(' ')}" fill="none" stroke="${which === 'raw' ? C.red : C.teal}" stroke-width="3"/>`;
    d.forEach(([p, q]) => { o += `<circle cx="${X(p)}" cy="${Y(q)}" r="6" fill="${which === 'raw' ? C.red : C.teal}"/>`; });
    o += `<text x="${S / 2 + 10}" y="${S - 6}" class="t-s" text-anchor="middle">predicted probability (decile average)</text><text x="14" y="${S / 2}" class="t-s" transform="rotate(-90 14 ${S / 2})" text-anchor="middle">observed rate</text></svg>`;
    $('.svgbox', el).innerHTML = `<div style="max-width:380px">${o}</div>`;
    $('#calnote', el).innerHTML = which === 'raw' ? 'Every point sits below the diagonal: when the raw model says 52%, only 27% happen. Ranking is fine, the numbers are too big.' : 'Same ranking (AUROC unchanged), but now a predicted 27% means about 27%. Care managers can read the number literally.';
  };
  $$('[data-c]', el).forEach(b => b.onclick = () => { which = b.dataset.c; $$('[data-c]', el).forEach(x => x.setAttribute('aria-pressed', String(x === b))); draw(); });
  draw();
};

/* ===== 6. SHAP waterfall (illustrative member) ===== */
W.shap = el => {
  head(el, 'Read a SHAP explanation', 'An illustrative member (numbers made up for teaching, in the style of our model). The model starts at the average risk, then each feature pushes it up (red) or down (blue). Click a feature to switch it off and see the prediction move.');
  const f = [['condition_count = 6', .62], ['hcc_risk_score = 2.9', .41], ['ip_admits_12mo = 2', .35], ['vital_oxygen_saturation = 92', .22], ['age = 78', .12], ['op_visits_6mo = 9', -.18], ['last_discharge_to_home = 1', -.14], ['lab_albumin_value = 4.1', -.09]];
  const off = new Set(), base = -3.0;
  el.insertAdjacentHTML('beforeend', '<div class="svgbox"></div><div class="stat"></div>');
  const draw = () => {
    const Wd = 760, rowH = 34, H = 70 + f.length * rowH, X = v => 300 + (v - (-3.4)) / 2.4 * (Wd - 330);
    let o = svgEl(Wd, H), cur = base;
    o += `<line x1="${X(base)}" x2="${X(base)}" y1="10" y2="${H - 30}" stroke="${C.ink3}" stroke-dasharray="3 3"/><text x="${X(base)}" y="${H - 10}" class="t-s" text-anchor="middle">average member (log-odds ${base})</text>`;
    f.forEach(([n, v], i) => {
      const y = 20 + i * rowH, on = !off.has(i), nx = cur + (on ? v : 0);
      o += `<g data-i="${i}" style="cursor:pointer" tabindex="0" role="button" aria-label="toggle ${esc(n)}"><rect x="0" y="${y - 4}" width="${Wd}" height="${rowH - 4}" fill="transparent"/><text x="290" y="${y + 16}" text-anchor="end" class="t-m" style="opacity:${on ? 1 : .35}">${esc(n)}</text>`;
      o += `<rect x="${Math.min(X(cur), X(cur + v))}" y="${y}" width="${Math.abs(X(cur + v) - X(cur))}" height="22" rx="4" fill="${v > 0 ? C.red : C.blue}" opacity="${on ? 1 : .15}"/>`;
      o += `<text x="${Math.max(X(cur), X(cur + v)) + 6}" y="${y + 16}" class="t-s">${on ? (v > 0 ? '+' : '') + fmt(v) : 'off'}</text></g>`;
      cur = nx;
    });
    o += '</svg>';
    $('.svgbox', el).innerHTML = o;
    $('.stat', el).innerHTML = `<div><b>${fmt(sig(base) * 100, 1)}%</b><span>average risk</span></div><div><b style="color:${C.red}">${fmt(sig(cur) * 100, 1)}%</b><span>this member's predicted risk</span></div><div><b>${fmt(cur - base)}</b><span>sum of SHAP values (log-odds)</span></div>`;
    $$('g[data-i]', el).forEach(g => { const t = () => { const i = +g.dataset.i; off.has(i) ? off.delete(i) : off.add(i); draw(); }; g.onclick = t; g.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); t(); } }; });
  };
  draw();
};

/* ===== 7. PSI ===== */
W.psi = el => {
  head(el, 'Make the data drift', 'The blue bars are a feature (say, age) in the training data, split into 10 equal-count bins. The yellow bars are this month\'s members. Shift and stretch this month\'s data and watch the Population Stability Index.');
  el.insertAdjacentHTML('beforeend', `<div class="row2"><div><label for="sh">Shift: <b id="shv"></b></label><input id="sh" type="range" min="-1.5" max="1.5" step="0.05" value="0"></div><div><label for="sp">Spread: <b id="spv"></b></label><input id="sp" type="range" min="0.5" max="2" step="0.05" value="1"></div></div><div class="svgbox"></div><div class="stat"></div>`);
  const r = rng(5), ref = [], z = []; for (let i = 0; i < 4000; i++) { ref.push(randn(r)); z.push(randn(r)); }
  const srt = [...ref].sort((a, b) => a - b), edges = [];
  for (let k = 1; k < 10; k++) edges.push(srt[Math.floor(k * srt.length / 10)]);
  const bin = v => { let b = 0; while (b < 9 && v > edges[b]) b++; return b; };
  const frac = arr => { const c = Array(10).fill(0); arr.forEach(v => c[bin(v)]++); return c.map(x => Math.max(x / arr.length, 1e-4)); };
  const e = frac(ref);
  const draw = () => {
    const sh = +$('#sh', el).value, sp = +$('#sp', el).value;
    $('#shv', el).textContent = fmt(sh); $('#spv', el).textContent = fmt(sp);
    const a = frac(z.map(v => v * sp + sh));
    const psi = a.reduce((s, ai, i) => s + (ai - e[i]) * Math.log(ai / e[i]), 0);
    const Wd = 760, H = 230, bw = (Wd - 60) / 10, Y = v => H - 30 - v * 500;
    let o = svgEl(Wd, H);
    for (let i = 0; i < 10; i++) {
      const x = 30 + i * bw;
      o += `<rect x="${x + 6}" y="${Y(e[i])}" width="${bw / 2 - 8}" height="${H - 30 - Y(e[i])}" fill="${C.blue}" rx="3"/>`;
      o += `<rect x="${x + bw / 2}" y="${Y(Math.min(a[i], .38))}" width="${bw / 2 - 8}" height="${H - 30 - Y(Math.min(a[i], .38))}" fill="${C.yel}" rx="3"/>`;
      o += `<text x="${x + bw / 2}" y="${H - 10}" class="t-s" text-anchor="middle">bin ${i + 1}</text>`;
    }
    o += '</svg>';
    $('.svgbox', el).innerHTML = o;
    const cls = psi < .1 ? ['ok', 'stable'] : psi < .25 ? ['mid', 'moderate drift'] : ['bad', 'major drift'];
    $('.stat', el).innerHTML = `<div><b>${fmt(psi, 3)}</b><span>PSI</span></div><div><span class="pill ${cls[0]}">${cls[1]}</span><span style="display:block;margin-top:6px">&lt; 0.10 stable · 0.10 to 0.25 moderate · &gt; 0.25 major</span></div>`;
  };
  $('#sh', el).oninput = draw; $('#sp', el).oninput = draw; draw();
};

/* ===== 8. promotion gate (mirrors mlops/registry.py) ===== */
W.gate = el => {
  head(el, 'Be the promotion gate', 'This is the rule in <code>mlops/registry.py</code>: both models are re-scored on the same holdout; the challenger becomes champion only if its AUPRC is strictly higher and it passes the fairness check.');
  el.insertAdjacentHTML('beforeend', `<div class="row2"><div><label for="ga">Champion AUPRC: <b id="gav"></b></label><input id="ga" type="range" min="0.15" max="0.35" step="0.001" value="0.249"></div><div><label for="gb">Challenger AUPRC: <b id="gbv"></b></label><input id="gb" type="range" min="0.15" max="0.35" step="0.001" value="0.256"></div></div><div class="ctrls"><button class="btn" id="gf" aria-pressed="true">Fairness check: passed</button><button class="btn" id="gx" aria-pressed="false">--force: off</button></div><div class="out"></div>`);
  let fair = true, force = false;
  const draw = () => {
    const a = +$('#ga', el).value, b = +$('#gb', el).value; $('#gav', el).textContent = fmt(a, 3); $('#gbv', el).textContent = fmt(b, 3);
    const beats = b > a, ok = force || (beats && fair);
    const reason = force && !(beats && fair) ? 'forced' : `auprc: challenger ${fmt(b, 4)} vs champion ${fmt(a, 4)}; fairness ${fair ? 'passed' : 'FAILED'}`;
    $('.out', el).innerHTML = `<div class="stat"><div><span class="pill ${ok ? 'ok' : 'bad'}">${ok ? 'PROMOTED' : 'KEPT CHAMPION'}</span></div></div><div class="log">{\n  "promoted": ${ok},\n  "reason": "${reason}",\n  "aliases_after": {"champion": "${ok ? 'v4 (was challenger)' : 'v3'}", "previous_champion": "${ok ? 'v3' : 'unchanged'}"}\n}</div>`;
  };
  $('#ga', el).oninput = draw; $('#gb', el).oninput = draw;
  $('#gf', el).onclick = e => { fair = !fair; e.target.textContent = 'Fairness check: ' + (fair ? 'passed' : 'failed'); draw(); };
  $('#gx', el).onclick = e => { force = !force; e.target.textContent = '--force: ' + (force ? 'on' : 'off'); draw(); };
  draw();
};

/* ===== 9. Spark shuffle ===== */
W.shuffle = el => {
  head(el, 'See a shuffle', 'Twelve claims spread over three partitions (three machines). <code>groupBy("member_id")</code> needs all claims of one member on one machine, so Spark moves rows across the network by hashing the key. That move is the shuffle, usually the slowest step of a job.');
  el.insertAdjacentHTML('beforeend', `<div class="ctrls"><button class="btn primary" id="go">Run groupBy("member_id").sum("paid")</button><button class="btn" id="bk">Reset</button></div><div class="svgbox"></div><p class="wd" id="sn"></p>`);
  const mem = ['M01', 'M02', 'M03', 'M04'], colr = { M01: C.teal, M02: C.yel, M03: C.red, M04: C.blue };
  const rows = []; const r = rng(2); for (let i = 0; i < 12; i++) rows.push({ m: mem[Math.floor(r() * 4)], paid: 50 + Math.floor(r() * 400), p: i % 3 });
  const hashP = m => ({ M01: 0, M02: 1, M03: 2, M04: 0 }[m]);
  let after = false;
  const draw = () => {
    const Wd = 760, H = 330, colW = Wd / 3;
    let o = svgEl(Wd, H);
    for (let p = 0; p < 3; p++) o += `<rect x="${p * colW + 10}" y="10" width="${colW - 20}" height="${H - 20}" rx="14" class="bx"/><text x="${p * colW + colW / 2}" y="34" text-anchor="middle" class="t-h">partition ${p}</text>`;
    const slot = [0, 0, 0];
    rows.forEach(rw => {
      const p = after ? hashP(rw.m) : rw.p, k = slot[p]++;
      const x = p * colW + 26, y = 48 + k * 34;
      o += `<g style="transition:transform .6s" transform="translate(${x},${y})"><rect width="${colW - 52}" height="28" rx="7" fill="${colr[rw.m]}" opacity=".9"/><text x="10" y="19" class="t-m dark">${rw.m}  paid=${rw.paid}</text></g>`;
    });
    o += '</svg>';
    $('.svgbox', el).innerHTML = o;
    $('#sn', el).textContent = after ? 'After the shuffle every member lives on exactly one partition, so each machine can add up its own members with no more talking. hash(M01) and hash(M04) happened to land on the same partition: that is fine.' : 'Before: rows sit wherever they were read from the files, so one member\'s claims are scattered.';
  };
  $('#go', el).onclick = () => { after = true; draw(); };
  $('#bk', el).onclick = () => { after = false; draw(); };
  draw();
};

/* ===== 10. Delta transaction log ===== */
W.delta = el => {
  head(el, 'Write to a Delta table', 'A Delta table is Parquet files plus a folder called <code>_delta_log</code>. Every write adds one numbered JSON commit saying which files were added or removed. Click the operations, then use time travel.');
  el.insertAdjacentHTML('beforeend', `<div class="ctrls"><button class="btn" data-op="append">INSERT new claims</button><button class="btn" data-op="update">UPDATE a claim</button><button class="btn" data-op="delete">DELETE bad rows</button><button class="btn" data-op="optimize">OPTIMIZE</button></div><div class="row2"><div><b>_delta_log/</b><div class="log" id="dl"></div></div><div><b>Live data files</b><div class="log" id="df"></div></div></div><label for="tt" style="margin-top:12px">Time travel: <code id="ttv">VERSION AS OF 0</code></label><input id="tt" type="range" min="0" max="0" step="1" value="0">`);
  let files = ['part-000.parquet', 'part-001.parquet'], n = 2;
  const vers = [{ op: 'CREATE TABLE', add: [...files], rm: [], files: [...files] }];
  const draw = (v = vers.length - 1) => {
    $('#dl', el).textContent = vers.map((x, i) => `${String(i).padStart(20, '0')}.json  ${x.op}\n   add: ${x.add.join(', ') || '-'}\n   remove: ${x.rm.join(', ') || '-'}`).join('\n');
    $('#df', el).textContent = vers[v].files.join('\n');
    const tt = $('#tt', el); tt.max = vers.length - 1; tt.value = v; $('#ttv', el).textContent = 'VERSION AS OF ' + v;
  };
  $$('[data-op]', el).forEach(b => b.onclick = () => {
    const op = b.dataset.op, cur = [...vers[vers.length - 1].files]; let add = [], rm = [];
    const nf = () => `part-${String(n++).padStart(3, '0')}.parquet`;
    if (op === 'append') add = [nf()];
    if (op === 'update' || op === 'delete') { rm = [cur[0]]; add = [nf()]; }
    if (op === 'optimize') { rm = cur; add = [nf()]; }
    const next = cur.filter(f => !rm.includes(f)).concat(add);
    vers.push({ op: { append: 'WRITE (append)', update: 'UPDATE', delete: 'DELETE', optimize: 'OPTIMIZE' }[op], add, rm, files: next });
    draw();
  });
  $('#tt', el).oninput = e => draw(+e.target.value);
  draw();
};

/* ===== 11. Kafka partitions and consumer groups ===== */
W.kafka = el => {
  head(el, 'Run a tiny Kafka', 'The topic <code>portal-events</code> has 3 partitions. Messages with the same key (user id) always go to the same partition, so their order is kept. Consumers in one group split the partitions between them. Add or remove consumers to see a rebalance.');
  el.insertAdjacentHTML('beforeend', `<div class="ctrls"><button class="btn primary" id="kp">Produce 6 events</button><button class="btn" id="ka">Add consumer</button><button class="btn" id="kr">Remove consumer</button><button class="btn" id="kc">Consume</button></div><div class="svgbox"></div><p class="wd" id="kn"></p>`);
  const users = ['u17', 'u42', 'u08', 'u99', 'u23'], part = u => [...u].reduce((a, c) => a + c.charCodeAt(0), 0) % 3;
  const logs = [[], [], []], off = [0, 0, 0]; let consumers = 1, seq = 0;
  const r = rng(9);
  const draw = () => {
    const Wd = 800, H = 300; let o = svgEl(Wd, H);
    o += `<text x="20" y="24" class="t-h">topic: portal-events</text>`;
    for (let p = 0; p < 3; p++) {
      const y = 44 + p * 80;
      o += `<text x="20" y="${y + 30}" class="t-s">partition ${p}</text>`;
      logs[p].slice(-9).forEach((m, k) => {
        const idx = logs[p].length - Math.min(9, logs[p].length) + k, done = idx < off[p];
        o += `<rect x="${100 + k * 52}" y="${y + 8}" width="46" height="40" rx="6" fill="${done ? C.p2 : C.teal}" stroke="${C.line}"/><text x="${123 + k * 52}" y="${y + 26}" class="t-m ${done ? '' : 'dark'}" text-anchor="middle">${m.u}</text><text x="${123 + k * 52}" y="${y + 41}" class="t-s ${done ? '' : 'dark'}" text-anchor="middle">off ${idx}</text>`;
      });
      const owner = p % consumers;
      o += `<line x1="580" x2="640" y1="${y + 28}" y2="${y + 28}" stroke="${[C.yel, C.red, C.blue][owner]}" stroke-width="3"/>`;
    }
    for (let c = 0; c < consumers; c++) {
      const y = 44 + c * 80;
      o += `<rect x="645" y="${y + 6}" width="140" height="44" rx="10" fill="${[C.yel, C.red, C.blue][c]}"/><text x="715" y="${y + 33}" class="t-h dark" text-anchor="middle">consumer ${c + 1}</text>`;
    }
    o += '</svg>';
    $('.svgbox', el).innerHTML = o;
    const own = c => [0, 1, 2].filter(p => p % consumers === c).join(', ');
    $('#kn', el).textContent = `Group "threat-detector" has ${consumers} consumer${consumers > 1 ? 's' : ''}. ` + Array.from({ length: consumers }, (_, c) => `Consumer ${c + 1} reads partition(s) ${own(c)}.`).join(' ') + ' Grey boxes are already consumed: their offsets are committed.';
  };
  $('#kp', el).onclick = () => { for (let i = 0; i < 6; i++) { const u = users[Math.floor(r() * users.length)]; logs[part(u)].push({ u, s: seq++ }); } draw(); };
  $('#ka', el).onclick = () => { consumers = Math.min(3, consumers + 1); draw(); };
  $('#kr', el).onclick = () => { consumers = Math.max(1, consumers - 1); draw(); };
  $('#kc', el).onclick = () => { for (let p = 0; p < 3; p++) off[p] = logs[p].length; draw(); };
  if (PRINT) { $('#kp', el).onclick(); $('#kp', el).onclick(); $('#ka', el).onclick(); }
  draw();
};

/* ===== 12. sliding window + rule R1 ===== */
W.window = el => {
  head(el, 'A sliding window catches a burst', 'Login attempts from one IP address arrive over time. The detector keeps a 5-minute window per IP. Rule R1 fires when the window holds 15 or more failures across 8 or more usernames. Press play.');
  el.insertAdjacentHTML('beforeend', `<div class="ctrls"><button class="btn primary" id="wp">Play</button><button class="btn" id="wr">Reset</button></div><div class="svgbox"></div><div class="stat"></div>`);
  const r = rng(4), evs = [];
  let t = 0; for (let i = 0; i < 18; i++) { t += 20 + r() * 50; evs.push({ t, fail: r() < .3, u: 'u' + Math.floor(r() * 3) }); }
  const burst = t + 30; for (let i = 0; i < 26; i++) { evs.push({ t: burst + i * 6 + r() * 4, fail: true, u: 'x' + i }); }
  t = burst + 200; for (let i = 0; i < 8; i++) { t += 30 + r() * 40; evs.push({ t, fail: r() < .3, u: 'u' + Math.floor(r() * 3) }); }
  const T = evs[evs.length - 1].t + 20, span = 300;
  let now = 0, timer = null, fired = null;
  const draw = () => {
    const Wd = 800, H = 170, X = v => 20 + v / T * (Wd - 40);
    let o = svgEl(Wd, H);
    o += `<rect x="${X(Math.max(0, now - span))}" y="20" width="${X(now) - X(Math.max(0, now - span))}" height="90" rx="8" fill="${C.blue}" opacity=".3"/>`;
    o += `<line x1="${X(now)}" x2="${X(now)}" y1="14" y2="116" stroke="${C.yel}" stroke-width="2"/>`;
    evs.filter(e => e.t <= now).forEach(e => { o += `<rect x="${X(e.t) - 3}" y="${e.fail ? 40 : 76}" width="6" height="22" rx="2" fill="${e.fail ? C.red : C.teal}"/>`; });
    o += `<text x="20" y="140" class="t-s" style="fill:${C.red}">▮ failed login</text><text x="140" y="140" class="t-s" style="fill:${C.teal}">▮ successful login</text><text x="300" y="140" class="t-s" style="fill:#9aa6ff">shaded: last 5 minutes</text>`;
    if (fired !== null) o += `<text x="${X(fired)}" y="160" class="t-h" style="fill:${C.yel}">R1 fired here</text>`;
    o += '</svg>';
    $('.svgbox', el).innerHTML = o;
    const win = evs.filter(e => e.t <= now && e.t > now - span && e.fail);
    const users = new Set(win.map(e => e.u)).size;
    if (fired === null && win.length >= 15 && users >= 8) fired = now;
    $('.stat', el).innerHTML = `<div><b>${win.length}</b><span>failures in window (need 15)</span></div><div><b>${users}</b><span>distinct usernames (need 8)</span></div><div><span class="pill ${fired !== null ? 'bad' : 'ok'}">${fired !== null ? 'ALERT: credential_stuffing' : 'quiet'}</span></div>`;
  };
  const stop = () => { clearInterval(timer); timer = null; $('#wp', el).textContent = 'Play'; };
  $('#wp', el).onclick = () => { if (timer) return stop(); $('#wp', el).textContent = 'Pause'; timer = setInterval(() => { now += 8; if (now >= T) { now = T; stop(); } draw(); }, 40); };
  $('#wr', el).onclick = () => { stop(); now = 0; fired = null; draw(); };
  if (PRINT) { for (now = 0; now < T; now += 8) draw(); now = T; }
  draw();
};

/* ===== 13. EWMA rate monitor ===== */
W.ewma = el => {
  head(el, 'Tune the rate monitor', 'Each bar is a 5-minute bucket of failed logins against usernames that do not exist. The line is the exponentially weighted average. A bucket alerts when it is more than z standard deviations above that average (and has at least 10). Around bucket 140 a slow, spread-out attack starts.');
  el.insertAdjacentHTML('beforeend', `<label for="ez">z threshold: <b id="ezv"></b></label><input id="ez" type="range" min="2" max="10" step="0.5" value="5"><div class="svgbox"></div><div class="stat"></div>`);
  const r = rng(21), xs = [];
  for (let i = 0; i < 220; i++) { const base = 3 + 2 * Math.sin(i / 288 * 2 * Math.PI * 3); let v = Math.max(0, Math.round(base + randn(r) * 1.8)); if (i >= 140 && i < 175) v += 9 + Math.round(r() * 8); xs.push(v); }
  const draw = () => {
    const z = +$('#ez', el).value; $('#ezv', el).textContent = z;
    let mean = 0, vr = 1, seen = 0; const al = [], mline = [];
    xs.forEach((x, i) => { const sd = Math.max(Math.sqrt(vr), 1), zz = (x - mean) / sd, a = seen >= 30 && x >= 10 && zz >= z; al.push(a); mline.push(mean); if (!a) { const d = x - mean; mean += 0.05 * d; vr = (1 - 0.05) * (vr + 0.05 * d * d); } seen++; });
    const Wd = 800, H = 220, bw = (Wd - 40) / xs.length, Y = v => H - 24 - v * 6.5;
    let o = svgEl(Wd, H);
    xs.forEach((x, i) => { o += `<rect x="${20 + i * bw}" y="${Y(x)}" width="${Math.max(1, bw - .6)}" height="${H - 24 - Y(x)}" fill="${al[i] ? C.red : C.p2}"/>`; });
    o += `<polyline points="${mline.map((m, i) => (20 + i * bw) + ',' + Y(m)).join(' ')}" fill="none" stroke="${C.yel}" stroke-width="2"/>`;
    o += `<rect x="${20 + 140 * bw}" y="8" width="${35 * bw}" height="6" fill="${C.red}" opacity=".6"/><text x="${20 + 140 * bw}" y="${H - 6}" class="t-s">attack window</text></svg>`;
    $('.svgbox', el).innerHTML = o;
    const first = al.findIndex(Boolean), fpos = al.filter((a, i) => a && (i < 140 || i >= 175)).length;
    $('.stat', el).innerHTML = `<div><b>${first < 0 ? 'never' : first >= 140 ? ((first - 140) * 5) + ' min' : 'early'}</b><span>time to first alert after attack start</span></div><div><b>${fpos}</b><span>false alarms outside the attack</span></div>`;
  };
  $('#ez', el).oninput = draw; draw();
};

/* ===== 14. Levenshtein lookalike domains ===== */
W.lev = el => {
  head(el, 'Spot a lookalike domain', 'Attackers register domains one or two letters away from a real partner. The email model computes the edit distance (Levenshtein) from the sender\'s domain to every trusted domain. Type a domain.');
  el.insertAdjacentHTML('beforeend', `<label for="lv">Sender domain</label><input id="lv" type="text" value="lakeshorhp.example" autocomplete="off" spellcheck="false"><div class="out" style="margin-top:12px"></div>`);
  const trusted = ['riverbendortho.example', 'claimbridge.example', 'medsupplyco.example', 'paylinehr.example', 'northpointclinic.example', 'summitcardiology.example', 'harborimaging.example', 'lakeshorehp.example'];
  const lev = (a, b) => { if (a === b) return 0; let prev = [...Array(b.length + 1).keys()]; for (let i = 1; i <= a.length; i++) { const cur = [i]; for (let j = 1; j <= b.length; j++) cur.push(Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] !== b[j - 1] ? 1 : 0))); prev = cur; } return prev[b.length]; };
  const draw = () => {
    const d = $('#lv', el).value.trim().toLowerCase();
    const res = trusted.map(t => [t, lev(d.split('.')[0], t.split('.')[0])]).sort((a, b) => a[1] - b[1]);
    const best = res[0];
    const verdict = best[1] === 0 ? ['ok', 'exact trusted domain'] : best[1] <= 2 ? ['bad', 'lookalike of ' + best[0]] : ['mid', 'unrelated domain'];
    $('.out', el).innerHTML = `<div class="stat"><div><b>${best[1]}</b><span>closest distance</span></div><div><span class="pill ${verdict[0]}">${esc(verdict[1])}</span></div></div>` + res.slice(0, 4).map(([t, n]) => `<div class="mono" style="margin:4px 0">${esc(t)} <span style="color:${n <= 2 && n > 0 ? C.red : C.ink3}">distance ${n}</span></div>`).join('');
  };
  $('#lv', el).oninput = draw; draw();
};

/* ===== 15. git graph ===== */
W.git = el => {
  head(el, 'Branch, commit, merge', 'Each circle is a commit (a saved snapshot). Make a feature branch, commit on it, then merge it back, which is what a pull request does.');
  el.insertAdjacentHTML('beforeend', `<div class="ctrls"><button class="btn" id="gc">git commit</button><button class="btn" id="gb">git switch -c feature</button><button class="btn" id="gm">git switch main</button><button class="btn" id="gg">git merge feature</button><button class="btn" id="g0">Reset</button></div><div class="svgbox"></div><div class="log" id="gl"></div>`);
  let commits, head, hasF, log;
  const reset = () => { commits = [{ id: 0, br: 'main', x: 0, par: [] }]; head = 'main'; hasF = false; log = ['$ git init && git commit -m "first commit"']; };
  const tip = b => [...commits].reverse().find(c => c.br === b || (b === 'main' && c.merge));
  const draw = () => {
    const Wd = 800, H = 170; let o = svgEl(Wd, H);
    const pos = c => [40 + c.x * 70, c.br === 'feature' ? 120 : 50];
    commits.forEach(c => c.par.forEach(p => { const a = pos(commits[p]), b = pos(c); o += `<path d="M${a[0]},${a[1]} C${(a[0] + b[0]) / 2},${a[1]} ${(a[0] + b[0]) / 2},${b[1]} ${b[0]},${b[1]}" stroke="${c.br === 'feature' ? C.yel : C.teal}" stroke-width="3" fill="none"/>`; }));
    commits.forEach(c => { const [x, y] = pos(c); o += `<circle cx="${x}" cy="${y}" r="13" fill="${c.br === 'feature' ? C.yel : C.teal}"/><text x="${x}" y="${y + 4}" text-anchor="middle" class="t-m dark">${c.id}</text>`; });
    const t = tip(head); if (t) { const [x, y] = pos(t); o += `<text x="${x}" y="${y - 22}" text-anchor="middle" class="t-h" style="fill:${C.red}">HEAD → ${head}</text>`; }
    o += `<text x="10" y="${H - 8}" class="t-s">teal = main, yellow = feature</text></svg>`;
    $('.svgbox', el).innerHTML = o; $('#gl', el).textContent = log.join('\n');
  };
  const nx = () => Math.max(...commits.map(c => c.x)) + 1;
  $('#gc', el).onclick = () => { const p = tip(head); commits.push({ id: commits.length, br: head, x: nx(), par: [p.id] }); log.push(`$ git commit -m "change ${commits.length - 1}"   (on ${head})`); draw(); };
  $('#gb', el).onclick = () => { if (hasF) { log.push('fatal: a branch named \'feature\' already exists'); return draw(); } hasF = true; const p = tip('main'); commits.push({ id: commits.length, br: 'feature', x: nx(), par: [p.id] }); head = 'feature'; log.push('$ git switch -c feature && git commit -m "start feature"'); draw(); };
  $('#gm', el).onclick = () => { head = 'main'; log.push('$ git switch main'); draw(); };
  $('#gg', el).onclick = () => { if (!hasF || head !== 'main') { log.push(head !== 'main' ? 'switch to main first' : 'nothing to merge'); return draw(); } const a = tip('main'), b = tip('feature'); commits.push({ id: commits.length, br: 'main', merge: true, x: nx(), par: [a.id, b.id] }); log.push('$ git merge feature   → merge commit ' + (commits.length - 1)); draw(); };
  $('#g0', el).onclick = () => { reset(); draw(); };
  reset(); draw();
};

/* ===== 16. Streamlit rerun model ===== */
W.rerun = el => {
  head(el, 'How Streamlit thinks', 'A Streamlit app is a script that runs top to bottom every time you touch a widget. The left side is the script; the right side is the page it draws. Move the slider and watch the run counter and the highlighted lines. Toggle caching to see why <code>@st.cache_data</code> matters.');
  const lines = ['import streamlit as st', 'import pandas as pd', '', '@st.cache_data', 'def load():            # 1.8 s the first time', '    return pd.read_parquet("scores.parquet")', '', 'df = load()', 'k = st.slider("Top N members", 5, 50, 10)', 'st.dataframe(df.nlargest(k, "risk"))'];
  el.insertAdjacentHTML('beforeend', `<div class="ctrls"><button class="btn" id="sc" aria-pressed="true">Cache: on</button></div><div class="row2"><pre class="log" id="ss" style="max-height:none"></pre><div><label for="sk">Top N members: <b id="skv">10</b></label><input id="sk" type="range" min="5" max="50" value="10"><div class="stat"></div><div class="log" id="sl"></div></div></div>`);
  let runs = 0, cache = true, cached = false, total = 0; const log = [];
  const run = () => {
    runs++; const slow = !(cache && cached); const t = slow ? 1.8 : 0.02; total += t; cached = true;
    log.unshift(`run ${runs}: load() ${slow ? 'executed (1.8 s)' : 'served from cache (0.02 s)'}`);
    $('#ss', el).innerHTML = lines.map((l, i) => `<span style="display:block;background:${i >= 7 ? 'rgba(247,228,99,.12)' : 'none'}">${esc(l) || ' '}</span>`).join('');
    $('.stat', el).innerHTML = `<div><b>${runs}</b><span>script runs</span></div><div><b>${fmt(total, 2)} s</b><span>total time spent loading</span></div>`;
    $('#sl', el).textContent = log.slice(0, 8).join('\n');
  };
  $('#sk', el).oninput = e => { $('#skv', el).textContent = e.target.value; run(); };
  $('#sc', el).onclick = e => { cache = !cache; cached = false; e.target.textContent = 'Cache: ' + (cache ? 'on' : 'off'); };
  run();
};

/* ===== 17. hash split ===== */
W.hashsplit = el => {
  head(el, 'Deterministic split by hashing', 'MLOps code puts every member in train, valid or test by hashing the member id: <code>md5(member_id) % 100</code>. Below 60 is train, 60 to 79 valid, 80 and above test. Same id, same answer, on any machine, forever. Type an id.');
  el.insertAdjacentHTML('beforeend', `<label for="hs">member_id</label><input id="hs" type="text" value="M0000123" spellcheck="false"><div class="out" style="margin-top:12px"></div>`);
  // compact MD5 (public-domain algorithm)
  function md5(s) { function L(k, d) { return (k << d) | (k >>> (32 - d)) } function K(G, k) { let I, d, F, H, x; F = G & 2147483648; H = k & 2147483648; I = G & 1073741824; d = k & 1073741824; x = (G & 1073741823) + (k & 1073741823); if (I & d) return x ^ 2147483648 ^ F ^ H; if (I | d) { if (x & 1073741824) return x ^ 3221225472 ^ F ^ H; else return x ^ 1073741824 ^ F ^ H } else return x ^ F ^ H } function r(d, F, k) { return (d & F) | (~d & k) } function q(d, F, k) { return (d & k) | (F & ~k) } function p(d, F, k) { return d ^ F ^ k } function n(d, F, k) { return F ^ (d | ~k) } function u(G, F, aa, Z, k, H, I) { G = K(G, K(K(r(F, aa, Z), k), I)); return K(L(G, H), F) } function f(G, F, aa, Z, k, H, I) { G = K(G, K(K(q(F, aa, Z), k), I)); return K(L(G, H), F) } function D(G, F, aa, Z, k, H, I) { G = K(G, K(K(p(F, aa, Z), k), I)); return K(L(G, H), F) } function t(G, F, aa, Z, k, H, I) { G = K(G, K(K(n(F, aa, Z), k), I)); return K(L(G, H), F) } function e(G) { let Z, F = G.length, x = F + 8, k = (x - (x % 64)) / 64, I = (k + 1) * 16, aa = Array(I - 1).fill(0), d = 0, H = 0; while (H < F) { Z = (H - (H % 4)) / 4; d = (H % 4) * 8; aa[Z] = aa[Z] | (G.charCodeAt(H) << d); H++ } Z = (H - (H % 4)) / 4; d = (H % 4) * 8; aa[Z] = aa[Z] | (128 << d); aa[I - 2] = F << 3; aa[I - 1] = F >>> 29; return aa } function B(x) { let k = '', F, d; for (d = 0; d <= 3; d++) { F = (x >>> (d * 8)) & 255; k += ('0' + F.toString(16)).slice(-2) } return k } let C2 = e(s), Y, X, W2, V, h, a = 1732584193, b = 4023233417, c = 2562383102, d = 271733878; const S = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21]; const T2 = [3614090360, 3905402710, 606105819, 3250441966, 4118548399, 1200080426, 2821735955, 4249261313, 1770035416, 2336552879, 4294925233, 2304563134, 1804603682, 4254626195, 2792965006, 1236535329, 4129170786, 3225465664, 643717713, 3921069994, 3593408605, 38016083, 3634488961, 3889429448, 568446438, 3275163606, 4107603335, 1163531501, 2850285829, 4243563512, 1735328473, 2368359562, 4294588738, 2272392833, 1839030562, 4259657740, 2763975236, 1272893353, 4139469664, 3200236656, 681279174, 3936430074, 3572445317, 76029189, 3654602809, 3873151461, 530742520, 3299628645, 4096336452, 1126891415, 2878612391, 4237533241, 1700485571, 2399980690, 4293915773, 2240044497, 1873313359, 4264355552, 2734768916, 1309151649, 4149444226, 3174756917, 718787259, 3951481745]; for (h = 0; h < C2.length; h += 16) { Y = a; X = b; W2 = c; V = d; for (let i = 0; i < 64; i++) { let g, fn; if (i < 16) { fn = u; g = i } else if (i < 32) { fn = f; g = (5 * i + 1) % 16 } else if (i < 48) { fn = D; g = (3 * i + 5) % 16 } else { fn = t; g = (7 * i) % 16 } const s2 = S[(Math.floor(i / 16)) * 4 + (i % 4)]; const nv = fn(a, b, c, d, C2[h + g] | 0, s2, T2[i]); a = d; d = c; c = b; b = nv } a = K(a, Y); b = K(b, X); c = K(c, W2); d = K(d, V) } return B(a) + B(b) + B(c) + B(d) }
  const draw = () => {
    const id = $('#hs', el).value; const hx = md5(id);
    let mod = 0; for (const ch of hx) mod = (mod * 16 + parseInt(ch, 16)) % 100;
    const sp = mod < 60 ? ['train', C.teal] : mod < 80 ? ['valid', C.yel] : ['test', C.red];
    $('.out', el).innerHTML = `<div class="mono" style="word-break:break-all">md5 = ${hx}</div><div class="stat"><div><b>${mod}</b><span>md5 as a number, mod 100</span></div><div><b style="color:${sp[1]}">${sp[0]}</b><span>split</span></div></div><div style="display:flex;height:16px;border-radius:8px;overflow:hidden;position:relative"><div style="width:60%;background:${C.teal}"></div><div style="width:20%;background:${C.yel}"></div><div style="width:20%;background:${C.red}"></div><div style="position:absolute;left:calc(${mod}% - 2px);top:-4px;width:4px;height:24px;background:#fff"></div></div>`;
  };
  $('#hs', el).oninput = draw; draw();
};

/* ---------------- start (after all widgets are defined) ---------------- */
if (!PRINT) {
  window.addEventListener('hashchange', () => show(location.hash));
  show(location.hash);
} else {
  $$('.widget[data-w]').forEach(initWidget);
}
}
