// CU Parking front end — mobile-first. Views: driver, security, admin.
{
const $ = id => document.getElementById(id);
const store = {
  get(k, d) { try { return localStorage.getItem(k) ?? d } catch (e) { return d } },
  set(k, v) { try { localStorage.setItem(k, v) } catch (e) {} },
};
let lang = store.get('cu-lang', 'ka');
let role = store.get('cu-role', 'driver');
let userId = +store.get('cu-user', '1');
let seenReceipt = +store.get('cu-receipt', '0');
let S = null, sel = null, eta = null, gateResult = null, guestOpen = false;
let best = null;   // ranked best spots from the Search module (A*)
let chat = null;   // last NLP answer
let camState = { status: null, stream: null, seen: null, busy: false };   // camera (neural network)
const camVideo = Object.assign(document.createElement('video'), { autoplay: true, muted: true, playsInline: true });
camVideo.className = 'cam-video';
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const haptic = () => { try { if (navigator.userActivation?.hasBeenActive) navigator.vibrate?.(8) } catch (e) {} };

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const t = (k, p = {}) => (I18N[lang][k] ?? k).replace(/\{(\w+)\}/g, (_, n) => esc(p[n]));
const money = v => (Math.round((+v || 0) * 100 + 1e-6) / 100).toFixed(2).replace('.', lang === 'ka' ? ',' : '.') + ' ₾';
const pct = v => Math.round(v * 100);
const pad = n => String(n).padStart(2, '0');
const hm = ts => { const d = new Date(ts * 1000); return pad(d.getHours()) + ':' + pad(d.getMinutes()); };
const dur = m => m < 60 ? `${m}<small>${t('min')}</small>` : `${Math.floor(m / 60)}:${pad(m % 60)}<small>${t('h')}</small>`;
const dec = v => String(v).replace('.', lang === 'ka' ? ',' : '.');
const isPhone = () => innerWidth < 900;
const diffBadge = (etaTs, arr) => {
  if (!etaTs) return `<span class="badge">${t('no_eta')}</span>`;
  const d = Math.round((arr - etaTs) / 60);
  return d < -2 ? `<span class="badge ok">${t('early', { m: -d })}</span>` : d > 2 ? `<span class="badge bad">${t('late', { m: d })}</span>` : `<span class="badge">${t('ontime')}</span>`;
};

async function api(path, body) {
  const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
  const j = await r.json();
  if (j.ok === false) toast(I18N[lang]['e_' + j.error] ? t('e_' + j.error, { t: hm(j.until) }) : t('e_generic'));
  return j;
}
let toastTimer;
function toast(msg) { const el = $('toast'); el.textContent = msg; el.classList.add('on'); clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove('on'), 2400); }

/* =====================================================================
   Map: an SVG whose viewBox is the camera. Pan, pinch, wheel, double-tap,
   inertia and animated fly-to. World units are decimetres.
   The yard is long from north to south, so the screen shows it turned a
   quarter turn: north on the left, the university at the bottom. The server
   keeps real yard coordinates; turn() converts them once, on arrival.
   ===================================================================== */
const svg = $('map');
const TURN = 150;
const turn = ([x, y]) => [y, TURN - x];
const WORLD = { x: -46, y: -47, w: 1000, h: 245 };
const cam = { cx: 200, cy: 75, w: WORLD.w };
let vw = 1, vh = 1, anim = null, spotEls = {};

const topInset = () => (role === 'driver' && isPhone()) ? 64 : 0;                       // floating header over the map
const bottomInset = () => (role === 'driver' && isPhone()) ? ($('panel').offsetHeight || 0) : 0; // bottom sheet over the map
const camH = (w = cam.w) => w * vh / vw;
const minW = () => Math.max(55, 70 * vw / vh);                                          // closest zoom: about one spot
const maxW = () => Math.max(WORLD.w, (WORLD.h + 10) * vw / (vh - topInset() - bottomInset() || vh)) * 1.02;

const startW = () => isPhone() ? Math.min(maxW(), WORLD.h * vw / (vh - topInset() - bottomInset() || vh)) : maxW();   // phone: full height, swipe sideways

function clampCam(c = cam) {
  c.w = Math.min(Math.max(c.w, minW()), maxW());
  const h = camH(c.w), ti = topInset() / vh * h, bi = bottomInset() / vh * h;
  if (c.w >= WORLD.w) c.cx = WORLD.x + WORLD.w / 2;
  else c.cx = Math.min(Math.max(c.cx, WORLD.x + c.w / 2), WORLD.x + WORLD.w - c.w / 2);
  const lo = WORLD.y + h / 2 - ti, hi = WORLD.y + WORLD.h - h / 2 + bi;
  c.cy = lo > hi ? (lo + hi) / 2 : Math.min(Math.max(c.cy, lo), hi);
  return c;
}
function applyCam() { const h = camH(); svg.setAttribute('viewBox', `${cam.cx - cam.w / 2} ${cam.cy - h / 2} ${cam.w} ${h}`); }
function toWorld(px, py) { const h = camH(); return [cam.cx - cam.w / 2 + px / vw * cam.w, cam.cy - h / 2 + py / vh * h]; }
function zoomAt(f, px, py) {
  const [wx, wy] = toWorld(px, py);
  cam.w = Math.min(Math.max(cam.w * f, minW()), maxW());
  cam.cx = wx - (px / vw - .5) * cam.w;
  cam.cy = wy - (py / vh - .5) * camH();
  clampCam(); applyCam();
}
function stopAnim() { if (anim) { cancelAnimationFrame(anim); anim = null; } }
function flyTo(target, ms = 420) {
  stopAnim();
  const from = { ...cam }, to = clampCam({ ...cam, ...target });
  if (reduced) { Object.assign(cam, to); applyCam(); return; }
  const t0 = performance.now(), ease = x => 1 - Math.pow(1 - x, 3);
  const step = now => {
    const k = ease(Math.min(1, (now - t0) / ms));
    cam.cx = from.cx + (to.cx - from.cx) * k; cam.cy = from.cy + (to.cy - from.cy) * k; cam.w = from.w + (to.w - from.w) * k;
    applyCam(); anim = k < 1 ? requestAnimationFrame(step) : null;
  };
  anim = requestAnimationFrame(step);
}
function spotCenter(id) {
  const s = S && S.spots.find(x => x.id === id); if (!s) return null;
  return [s.pts.reduce((a, p) => a + p[0], 0) / s.pts.length, s.pts.reduce((a, p) => a + p[1], 0) / s.pts.length];
}
function focusSpot(id, zoom = true) {
  const c = spotCenter(id); if (!c) return;
  const w = zoom ? Math.min(cam.w, Math.max(150, vw / 2.4)) : cam.w, h = camH(w);
  const visMid = (topInset() + (vh - topInset() - bottomInset()) / 2) / vh;  // centre of the visible strip
  flyTo({ cx: c[0], cy: c[1] - (visMid - .5) * h, w });
}
function fitAll() { flyTo({ w: maxW(), cx: WORLD.x + WORLD.w / 2, cy: WORLD.y + WORLD.h / 2 }); }

/* gestures */
const ptrs = new Map();
let g = null, lastTap = 0;
const rel = e => { const r = svg.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
svg.addEventListener('pointerdown', e => {
  svg.setPointerCapture(e.pointerId); stopAnim();
  ptrs.set(e.pointerId, rel(e));
  if (ptrs.size === 1) {
    const [x, y] = rel(e);
    g = { mode: 'pan', x0: x, y0: y, lx: x, ly: y, lt: performance.now(), vx: 0, vy: 0, moved: false, spot: e.target.closest?.('.spot')?.dataset.id || null };
  } else if (ptrs.size === 2) {
    const [a, b] = [...ptrs.values()];
    g = { mode: 'pinch', d: Math.hypot(a[0] - b[0], a[1] - b[1]), mx: (a[0] + b[0]) / 2, my: (a[1] + b[1]) / 2, moved: true };
  }
});
svg.addEventListener('pointermove', e => {
  if (!ptrs.has(e.pointerId) || !g) return;
  ptrs.set(e.pointerId, rel(e));
  if (g.mode === 'pan' && ptrs.size === 1) {
    const [x, y] = rel(e), now = performance.now(), dt = Math.max(1, now - g.lt);
    const dx = x - g.lx, dy = y - g.ly;
    if (!g.moved && Math.hypot(x - g.x0, y - g.y0) > 6) g.moved = true;
    if (g.moved) {
      cam.cx -= dx / vw * cam.w; cam.cy -= dy / vh * camH(); clampCam(); applyCam();
      g.vx = .8 * (dx / dt) + .2 * g.vx; g.vy = .8 * (dy / dt) + .2 * g.vy;
    }
    g.lx = x; g.ly = y; g.lt = now;
  } else if (g.mode === 'pinch' && ptrs.size === 2) {
    const [a, b] = [...ptrs.values()];
    const d = Math.hypot(a[0] - b[0], a[1] - b[1]), mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    cam.cx -= (mx - g.mx) / vw * cam.w; cam.cy -= (my - g.my) / vh * camH();
    zoomAt(g.d / d, mx, my);
    g.d = d; g.mx = mx; g.my = my;
  }
});
const endPtr = e => {
  if (!ptrs.has(e.pointerId)) return;
  ptrs.delete(e.pointerId);
  if (!g) return;
  if (g.mode === 'pinch') { if (ptrs.size === 0) g = null; else { const [p] = [...ptrs.values()]; g = { mode: 'pan', x0: p[0], y0: p[1], lx: p[0], ly: p[1], lt: performance.now(), vx: 0, vy: 0, moved: true }; } return; }
  if (ptrs.size) return;
  if (!g.moved && e.type === 'pointerup') {
    const now = performance.now(), [x, y] = rel(e);
    if (g.spot) pickSpot(g.spot);
    else if (now - lastTap < 300) { zoomAt(1, x, y); const [wx, wy] = toWorld(x, y); const w = cam.w / 1.8; const h = camH(w); flyTo({ w, cx: wx - (x / vw - .5) * w, cy: wy - (y / vh - .5) * h }, 300); }
    else if (sel) { sel = null; eta = null; syncSpots(); drawRoute(); render(true); }
    lastTap = now;
  } else if (g.moved && !reduced) {                                            // inertia
    let vx = g.vx, vy = g.vy, last = performance.now();
    const step = now => {
      const dt = now - last; last = now;
      cam.cx -= vx * dt / vw * cam.w; cam.cy -= vy * dt / vh * camH(); clampCam(); applyCam();
      vx *= Math.pow(.94, dt / 16); vy *= Math.pow(.94, dt / 16);
      anim = Math.hypot(vx, vy) > .02 ? requestAnimationFrame(step) : null;
    };
    if (Math.hypot(vx, vy) > .15) anim = requestAnimationFrame(step);
  }
  g = null;
};
svg.addEventListener('pointerup', endPtr);
svg.addEventListener('pointercancel', endPtr);
svg.addEventListener('wheel', e => { e.preventDefault(); stopAnim(); const [x, y] = rel(e); zoomAt(Math.exp(e.deltaY * (e.ctrlKey ? .01 : .0018)), x, y); }, { passive: false });
svg.addEventListener('keydown', e => {
  const k = e.key, step = cam.w * .15;
  if (k === '+' || k === '=') zoomAt(.8, vw / 2, vh / 2);
  else if (k === '-') zoomAt(1.25, vw / 2, vh / 2);
  else if (k.startsWith('Arrow')) { cam.cx += k === 'ArrowRight' ? step : k === 'ArrowLeft' ? -step : 0; cam.cy += k === 'ArrowDown' ? step : k === 'ArrowUp' ? -step : 0; clampCam(); applyCam(); }
  else if ((k === 'Enter' || k === ' ') && e.target.closest('.spot')) { e.preventDefault(); pickSpot(e.target.closest('.spot').dataset.id); }
  else return;
  e.preventDefault();
});
$('zIn').onclick = () => { haptic(); const h = camH(); flyTo({ w: cam.w / 1.6, cy: cam.cy }, 260); void h; };
$('zOut').onclick = () => { haptic(); flyTo({ w: cam.w * 1.6 }, 260); };
$('zFocus').onclick = () => { haptic(); const mine = S && S.spots.find(s => s.mine); if (mine) focusSpot(mine.id); else if (sel) focusSpot(sel); else fitAll(); };
new ResizeObserver(() => { const r = svg.getBoundingClientRect(); vw = r.width || 1; vh = r.height || 1; clampCam(); applyCam(); }).observe($('mapwrap'));

/* drawing */
const R = (cls, x, y, w, h, ex = '') => `<rect class="${cls}" x="${x}" y="${y}" width="${w}" height="${h}" ${ex}/>`;
const LBL = {
  ka: { bld: 'კავკასიის უნივერსიტეტი', annex: 'მიშენება', gate: 'ჭიშკარი', tech: 'ტექ. ნაგებობა', street: 'ახვინძის შესახვევი', n: 'ჩ' },
  en: { bld: 'Caucasus University', annex: 'Annex', gate: 'Gate', tech: 'Technical', street: 'Akhvindzis Lane', n: 'N' },
};
function drawBase() {
  const L = LBL[lang];
  let h = `<g transform="matrix(0 -1 1 0 0 ${TURN})">` + R('m-bg', -3000, -2000, 6000, 5000);
  h += R('m-street', 168, -2000, 40, 5000) + `<line class="m-dash" x1="188" y1="-2000" x2="188" y2="3000"/>`;
  h += R('m-yard', 0, 0, 167, 937) + R('m-plaza', 57, 374, 110, 194);
  h += R('m-pad', 3, 90, 53, 284, 'rx="2"');
  h += R('m-bld', -3000, -2000, 3000, 5000) + R('m-bld', -3000, -2000, 3167, 2000) + R('m-bld', -3000, 937, 3200, 2000);
  h += R('m-annex', 0, 374, 57, 139, 'rx="3"');
  h += R('m-booth', 148, 330, 17, 25, 'rx="3"') + R('m-booth', 148, 359, 17, 25, 'rx="3"');
  h += R('m-tech', 129, 613, 38, 186, 'rx="4"');
  for (let i = 0; i < 4; i++) h += R('m-unit', 136, 628 + i * 42, 24, 26, 'rx="3"');
  h += R('m-cage', 147, 802, 20, 135, 'rx="2"');
  h += `<line class="m-fence" x1="147" y1="0" x2="147" y2="328"/><line class="m-fence" x1="167" y1="470" x2="167" y2="600"/>`;
  h += `<line class="m-gate" x1="167" y1="390" x2="167" y2="464"/>`;
  h += '</g>';
  const label = (x, y, text, ex = '') => { const [X, Y] = turn([x, y]); return `<text class="m-lbl" x="${X}" y="${Y}" text-anchor="middle" dominant-baseline="central" ${ex}>${text}</text>`; };
  const [gx, gy] = turn([179, 427]);   // just outside the gate, clear of the route line
  h += `<g transform="translate(${gx} ${gy})"><rect class="m-gate-pill" x="-34" y="-17" width="68" height="34" rx="17"/><text class="m-gate-txt" text-anchor="middle" dominant-baseline="central">${L.gate}</text></g>`;
  h += label(-22, 460, L.bld) + label(28, 444, L.annex) + label(148, 706, L.tech) + label(180, 200, L.street);
  h += label(180, -20, '← ' + L.n, 'style="font-weight:800"');
  return h;
}
function carShape(s) {
  const p = s.pts, e1 = Math.hypot(p[1][0] - p[0][0], p[1][1] - p[0][1]), e2 = Math.hypot(p[2][0] - p[1][0], p[2][1] - p[1][1]);
  const [a, b] = e1 >= e2 ? [p[0], p[1]] : [p[1], p[2]];
  const ang = Math.atan2(b[1] - a[1], b[0] - a[0]) * 180 / Math.PI;
  const long = Math.max(e1, e2), short = Math.min(e1, e2);
  const L = Math.min(long * .8, 44), W = Math.min(short * .66, 18.5);
  const [cx, cy] = [p.reduce((q, r) => q + r[0], 0) / p.length, p.reduce((q, r) => q + r[1], 0) / p.length];
  return `<g class="car" transform="translate(${cx} ${cy}) rotate(${ang})"><rect class="body" x="${-L / 2}" y="${-W / 2}" width="${L}" height="${W}" rx="${W * .32}"/><rect class="glass" x="${-L * .18}" y="${-W * .36}" width="${L * .3}" height="${W * .72}" rx="${W * .16}"/><rect class="glass" x="${L * .22}" y="${-W * .32}" width="${L * .1}" height="${W * .64}" rx="${W * .1}" opacity=".7"/></g>`;
}
function drawMap() {
  if (!S) return;
  svg.setAttribute('aria-label', t('map_label'));
  svg.innerHTML = `<g>${drawBase()}</g><g id="route"></g><g id="spots">${S.spots.map(s => {
    const pts = s.pts.map(q => q.join(',')).join(' ');
    const [cx, cy] = spotCenter(s.id);
    const tag = s.type === 'vip' ? `<text class="stag vip" x="${cx}" y="${cy + 8}">VIP</text>` : s.type === 'disabled' ? `<text class="stag dis" x="${cx}" y="${cy + 9}">♿</text>` : s.type === 'staff' ? `<text class="stag vip" x="${cx}" y="${cy + 8}">STAFF</text>` : '';
    return `<g class="spot" data-id="${s.id}" tabindex="0" role="button"><polygon class="hit" points="${pts}"/><polygon class="ring" points="${pts}"/><polygon class="bay" points="${pts}"/>${carShape(s)}<text class="sid" x="${cx}" y="${cy - (tag ? 3 : 0)}">${s.id}</text>${tag}</g>`;
  }).join('')}</g>`;
  spotEls = {};
  svg.querySelectorAll('.spot').forEach(el => spotEls[el.dataset.id] = el);
  syncSpots(); drawRoute();
}
/* the A* route from the gate to the chosen best spot */
function drawRoute() {
  const g = $('route'); if (!g) return;
  const r = best && sel && best.find(b => b.spot === sel);
  if (!r || role !== 'driver') { g.innerHTML = ''; return; }
  const pts = r.path.map(p => p.join(',')).join(' '), end = r.path[r.path.length - 1];
  g.innerHTML = `<polyline class="route-bg" points="${pts}"/><polyline class="route" points="${pts}"/><circle class="route-end" cx="${end[0]}" cy="${end[1]}" r="4"/>`;
}
async function getBest() {
  haptic();
  const j = await (await fetch('/api/best?user_id=' + userId)).json();
  if (!j.ok || !j.best.length) { toast(t('none_free')); return; }
  best = j.best.map(b => ({ ...b, path: b.path.map(turn) })); sel = best[0].spot; eta = null;
  syncSpots(); drawRoute(); render(true);
  requestAnimationFrame(() => fitPoints(best[0].path));
}
function fitPoints(pts) {
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), pad = 40;
  const x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  const visH = Math.max(.25, (vh - topInset() - bottomInset()) / vh);
  const w = Math.max(minW(), x1 - x0, (y1 - y0) * vw / vh / visH);
  const visMid = (topInset() + (vh - topInset() - bottomInset()) / 2) / vh;
  flyTo({ cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 - (visMid - .5) * camH(w), w }, 520);
}
function zoneStats() {
  const z = {};
  for (const s of S.spots) { (z[s.zone] ||= { free: 0, pts: [] }); z[s.zone].pts.push(...s.pts); if (s.status === 'free' && canBook(s)) z[s.zone].free++; }
  return z;
}
function flyZone(zone) {
  haptic();
  const pts = zoneStats()[zone].pts, xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const visH = (vh - topInset() - bottomInset()) / vh;
  const w = Math.max(150, Math.min(maxW(), Math.max(Math.max(...xs) - Math.min(...xs) + 80, (Math.max(...ys) - Math.min(...ys) + 80) * vw / vh / Math.max(.3, visH))));
  const visMid = (topInset() + (vh - topInset() - bottomInset()) / 2) / vh;
  flyTo({ cx, cy: cy - (visMid - .5) * camH(w), w });
}
function canBook(s) {
  const me = S.users.find(u => u.id === userId); if (!me) return true;
  return s.type === 'regular' || (s.type === 'vip' && ['vip', 'guest'].includes(me.role)) || (s.type === 'staff' && me.role === 'staff') || (s.type === 'disabled' && !!me.disabled);
}
function syncSpots() {
  if (!S) return;
  for (const s of S.spots) {
    const el = spotEls[s.id]; if (!el) continue;
    if (el.dataset.st !== s.status) el.dataset.st = s.status;
    el.classList.toggle('mine', s.mine);
    el.classList.toggle('dim', role === 'driver' && s.status === 'free' && !canBook(s));
    const was = el.classList.contains('sel');
    el.classList.toggle('sel', s.id === sel);
    if (!was && s.id === sel) { el.classList.remove('sel'); void el.getBoundingClientRect(); el.classList.add('sel'); }
    el.setAttribute('aria-label', `${s.id}, ${t(s.mine ? 'mine' : s.status)}`);
  }
}
function pickSpot(id) {
  haptic();
  sel = sel === id ? null : id; eta = null;
  syncSpots(); drawRoute(); render(true);
  if (sel && role === 'driver') requestAnimationFrame(() => focusSpot(sel, false));
  if (sel && role === 'guard') { const r = $('r-spot'); if (r && [...r.options].some(o => o.value === sel)) { r.value = sel; guestOpen = true; render(true); $('r-spot').value = sel; } }
}

/* =====================================================================
   Panels
   ===================================================================== */
function progress(m) {
  const step = Math.min(3, Math.floor(m / 15));
  return `<div class="prog" data-k="prog">${[1, 1.5, 2, 3].map((k, i) => `<div class="${i === step ? 'on' : ''}"><p><i style="width:${Math.max(0, Math.min(1, (m - i * 15) / 15)) * 100}%"></i></p><span>×${dec(k)}</span></div>`).join('')}</div>`;
}
function driverView() {
  const my = S.my, me = S.users.find(u => u.id === userId) || S.users[0];
  if (my && ['done', 'cancelled', 'expired'].includes(my.status) && my.id > seenReceipt) {
    const sub = my.status === 'cancelled' ? t('end_cancelled') : my.status === 'expired' ? t('end_expired') : my.spot_id;
    return ['receipt' + my.id, `<div class="card"><p class="eyebrow">${t('receipt')} · ${esc(sub)}</p>
      <div class="sum"><span>${t('hold_part')}</span><b>${money(my.hold_cost)}</b></div>
      ${my.status === 'done' ? `<div class="sum"><span>${t('park_part')}</span><b>${money(my.park_cost)}</b></div>` : ''}
      <div class="sum tot"><span>${t('total')}</span><span>${money((my.hold_cost || 0) + (my.park_cost || 0))}</span></div>
      <p class="mut center" style="margin:2px 0 14px">${my.free ? t('free_vip') : t('paid_balance')} · ${t('paid_sim')}</p>
      <button type="button" class="btn pri full" data-act="ack" data-bid="${my.id}">${t('ok')}</button></div>`];
  }
  if (my && my.status === 'hold') {
    return ['hold' + my.id, `<div class="card"><div class="between" style="align-items:center"><p class="eyebrow" style="margin:0">${t('holding')} · <b style="color:var(--ink)">${esc(my.spot_id)}</b></p><span class="chip acc" data-k="mult">×${dec(my.mult)}</span></div>
      <div class="between mt12"><p class="hero" data-k="min">${dur(my.live_minutes)}</p><p class="hero" data-k="cost">${money(my.live_cost)}</p></div>
      ${progress(my.live_minutes)}
      <p class="mut" style="margin:8px 0 6px">${t('expires', { t: hm(my.created_at + 3600) })}${my.eta_at ? ' · ' + t('eta_at', { t: hm(my.eta_at) }) : ''}</p>
      <p class="mut" style="margin:0 0 12px">${t('enter_at_gate')}</p>
      <p class="mut center" style="margin:0" data-k="fcancel">${my.free_cancel ? t('free_cancel', { n: S.cancels.left }) : ''}</p>
      <button type="button" class="btn text full" data-act="cancel">${t('cancel')}</button></div>`];
  }
  if (my && my.status === 'parked') {
    return ['parked' + my.id, `<div class="card"><p class="eyebrow">${t('parked_title')} · <b style="color:var(--ink)">${esc(my.spot_id)}</b></p>
      <div class="between mt8"><p class="hero" data-k="min">${dur(my.live_minutes)}</p><p class="hero" data-k="cost">${money(my.live_cost + (my.hold_cost || 0))}</p></div>
      <p class="mut" style="margin:10px 0 0" data-k="rate">${t('now_rate', { p: money(my.price_now) })}</p>
      <p class="mut" style="margin:6px 0 0">${t('exit_at_gate')}</p></div>`];
  }
  if (sel) {
    const s = S.spots.find(x => x.id === sel);
    const head = `<div class="between" style="align-items:flex-start"><div><p class="eyebrow">${t('z_' + s.zone)}${s.type !== 'regular' ? ' · ' + t('type_' + s.type) : ''}</p><p class="title">${s.id}</p></div><button type="button" class="ib-x" data-act="close" aria-label="✕"><svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg></button></div>`;
    if (s.status !== 'free') return ['busy' + s.id, `<div class="card">${head}<p class="mut mt8">${t(s.status === 'parked' ? 'taken' : 'held')}</p></div>`];
    if (!canBook(s)) return ['no' + s.id, `<div class="card">${head}<p class="mut mt8">${t('not_for_you')}</p></div>`];
    const b = best && best.find(x => x.spot === s.id);
    const alts = b ? best.filter(x => x.spot !== s.id).map(x => `<button type="button" class="alt" data-alt="${x.spot}">${x.spot}<small>${t('walk_m', { m: x.walk_m })}</small></button>`).join('') : '';
    const why = b ? `<div class="chips mt12"><span class="chip acc">${b === best[0] ? t('best_tag') : t('others')} · ${t('walk_m', { m: b.walk_m })}</span>${b.preferred ? `<span class="chip">${t('your_type')}</span>` : ''}${alts}</div>` : '';
    const opts = [10, 20, 30, 45, null].map(m => `<button type="button" class="opt ${eta === m ? 'on' : ''}" data-eta="${m ?? ''}" aria-pressed="${eta === m}">${m ?? t('none')}</button>`).join('');
    const pause = s.type !== 'vip' && S.cancels?.until;
    return ['spot' + s.id + (pause ? 'p' : ''), `<div class="card">${head}${why}
      <p class="h3 mt16">${t('arrive_in')}</p><div class="opts" data-k="opts">${opts}</div>
      ${pause ? `<div class="banner bad mt16">${t('e_cancel_pause', { t: hm(pause) })}</div>` : ''}
      <button type="button" class="btn pri full mt16" data-act="book" ${pause ? 'disabled' : ''}>${t('book_btn')} <span class="price" data-k="rate">${money(S.hold_rate)}${t('per_h')}</span></button>
      <p class="mut center mt8" style="font-size:13px">${t('price_line')}</p></div>`];
  }
  const z = zoneStats(), order = ['A', 'B', 'C', 'D', 'E', 'F', 'G'];
  const zones = order.filter(k => z[k]).map(k => `<button type="button" class="zchip ${z[k].free ? '' : 'off'}" data-zone="${k}">${t('z_' + k)}<b>${z[k].free}</b></button>`).join('');
  const freeMine = Object.values(z).reduce((a, v) => a + v.free, 0);
  return ['pick', `<div class="card">
    <button type="button" class="btn acc full big" data-act="best" ${freeMine ? '' : 'disabled'}><svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><path d="M12 2.5l2.4 6.1 6.1 2.4-6.1 2.4L12 19.5l-2.4-6.1L3.5 11l6.1-2.4z" fill="currentColor"/></svg>${t('best_btn')}</button>
    <p class="mut center mt8">${t('or_tap')}</p>
    <form class="ask mt12" id="askForm"><input id="ask" autocomplete="off" enterkeyhint="send" placeholder="${t('ask_ph')}" aria-label="${t('ask_ph')}"><button type="submit" class="ask-go" aria-label="${t('send')}"><svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><path d="M4 12l15-7-5 15-3-6z" fill="currentColor"/></svg></button></form>
    <div data-k="chat">${chat ? `<div class="bubble ${chat.ok ? '' : 'bad'}">${esc(chatText(chat))}<small>${t('nlp_intent', { i: t('i_' + chat.intent), c: Math.round(chat.confidence * 100) })}</small></div>` : ''}</div>
    <div class="between mt16" style="align-items:center"><p class="h3" style="margin:0">${t('zones')}</p><span class="mut" data-k="free">${t('free_n', { n: freeMine })}</span></div>
    <div class="zones mt8" data-k="zones">${zones}</div>
    <div class="chips mt12" data-k="prices"><span class="chip">${t('park_rate', { p: money(S.park_price) })}</span>${S.hint ? `<span class="chip acc">↓ ${t('hint_cheaper', { t: hm(S.hint.at), p: money(S.hint.price) })}</span>` : ''}<span class="chip">${t('hold_rate', { p: money(S.hold_rate) })}</span></div>
    <div class="between mt12" style="align-items:center"><div class="row" style="display:flex;gap:6px;flex-wrap:wrap"><span class="chip" data-k="bal">${t('balance')} <b>${money(me.balance)}</b></span><span class="chip">${t('reliab')} <b>${me.reliability.score}%</b></span></div><button type="button" class="btn sm ghost" data-act="topup">${t('topup')} <span class="tag">${t('demo')}</span></button></div></div>`];
}
function chatText(r) {
  const p = r.params || {};
  if (r.reply === 'nlp_booked' && p.eta) return t('nlp_booked_eta', p);
  if (r.reply === 'e_cancel_pause') return t(r.reply, { t: hm(p.until) });
  if (r.reply === 'nlp_price') return t('nlp_price', { p: money(p.p) });
  return I18N[lang][r.reply] ? t(r.reply, p) : t('e_generic');
}
async function ask(text) {
  if (!text.trim()) return;
  haptic();
  const r = await (await fetch('/api/nlp', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: userId, text }) })).json();
  chat = r;
  if (r.reply === 'nlp_booked' || r.reply === 'nlp_cancelled') toast(chatText(r));
  const i = $('ask'); if (i) i.value = '';
  await refresh(); render(true);
}
async function camStatus() { try { camState.status = await (await fetch('/api/camera/status')).json(); } catch (e) {} }
async function camOn() {
  try {
    camState.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 960 } }, audio: false });
    camVideo.srcObject = camState.stream; render(true);
  } catch (e) { toast(t('cam_denied')); }
}
function frame() {
  const c = document.createElement('canvas'), w = camVideo.videoWidth, h = camVideo.videoHeight;
  if (!w) return null;
  c.width = w; c.height = h; c.getContext('2d').drawImage(camVideo, 0, 0, w, h);
  return c.toDataURL('image/jpeg', .85);
}
async function scan(gate, image) {
  if (camState.busy) return;
  image = image || (camState.stream && frame());
  if (!image) { toast(t('cam_denied')); return; }
  camState.busy = true; haptic();
  try {
    const r = await (await fetch('/api/camera', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image, gate }) })).json();
    if (!r.ok) { toast(t(r.error === 'no_model' ? 'cam_nomodel' : 'cam_loading')); return; }
    camState.seen = r.vision;
    if (r.gate) gateResult = r.gate;
  } finally { camState.busy = false; await refresh(); render(true); }
}
function feed(n = 12) {
  return `<ul class="feed">${S.events.slice(0, n).map(e => `<li><b>${hm(e.ts)}</b>${t('ev_' + e.kind, { ...e, total: money(e.total), cost: money(e.cost) })}</li>`).join('')}</ul>`;
}
function guardView() {
  const r = gateResult;
  let banner = '';
  const why = r && r.why ? `<div class="why"><span>${t('why')}:</span>${r.why.map(k => `<span class="wchip ${r.open ? 'ok' : 'bad'}">${r.open ? '✓' : '✕'} ${t('kb_' + k)}</span>`).join('')}</div>` : '';
  if (r && r.kind === 'enter') {
    if (r.open) banner = `<div class="banner ok">✓ ${t('r_open', { spot: r.spot })}</div>${why}`;
    else if (r.reason === 'confirm') banner = `<div class="confirm"><p class="h3" style="margin:0">${t('confirm_title', { c: Math.round(r.confidence * 100) })}</p><p class="mut">${esc(r.plate)} · ${t('r_confirm')} · ${esc(r.spot)}</p><button type="button" class="btn acc full" data-act="confirm">${t('confirm_btn')}</button></div>${why}`;
    else banner = `<div class="banner bad">✕ ${t(r.reason === 'already_inside' ? 'r_already' : 'r_nobook', { spot: r.spot })}</div>${why}`;
  }
  if (r && r.kind === 'exit') banner = r.open ? `<div class="banner ok">✓ ${t('r_exit', { total: money(r.total) })}${r.booth ? ' · ' + t('paid_booth') : ''}</div>` : `<div class="banner bad">✕ ${t('r_notin')}</div>`;
  const free = S.spots.filter(s => s.status === 'free' && (s.type === 'regular' || s.type === 'vip'));
  const inside = S.parked_list.map(p => `<div class="li"><div><span class="plate">${esc(p.plate)}</span><small>${esc(p.spot_id)} · ${hm(p.arrived_at)}${p.created_by === 'guard' ? ' · ' + t('guest') : ''}</small></div><button type="button" class="li-btn" data-exit="${esc(p.plate)}">${t('exit')}</button></div>`).join('') || `<p class="empty">${t('no_cars')}</p>`;
  const st = camState.status || {}, seen = camState.seen;
  const camCard = `<div class="card stack"><div class="between" style="align-items:center"><p class="h3" style="margin:0">${t('cam_title')} · AI</p>${st.report && st.report.accuracy != null ? `<span class="badge">${t('cam_acc', { a: Math.round(st.report.accuracy * 100), n: st.report.images })}</span>` : ''}</div>
      ${!st.ready ? `<p class="mut">${t(st.error === 'no_model' ? 'cam_nomodel' : 'cam_loading')}</p>` : ''}
      <div class="cam-slot ${camState.stream ? 'on' : ''}" id="camSlot">${camState.stream ? '' : `<button type="button" class="btn ghost full" data-act="camon">${t('cam_on')}</button>`}</div>
      <div class="grid2"><button type="button" class="btn pri" data-act="scan-in" ${st.ready ? '' : 'disabled'}><svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M4 8h3l2-2.5h6L17 8h3v11H4z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><circle cx="12" cy="13" r="3.2" fill="none" stroke="currentColor" stroke-width="2"/></svg>${t('cam_scan_in')}</button><button type="button" class="btn ghost" data-act="scan-out" ${st.ready ? '' : 'disabled'}><svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M4 8h3l2-2.5h6L17 8h3v11H4z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><circle cx="12" cy="13" r="3.2" fill="none" stroke="currentColor" stroke-width="2"/></svg>${t('cam_scan_out')}</button></div>
      <label class="btn sm ghost full upl" for="camFile">${t('cam_upload')}<input id="camFile" type="file" accept="image/*" capture="environment" hidden></label>
      <a class="btn sm ghost full" href="/gate" style="text-decoration:none;text-align:center">${t('gate_cam')}</a>
      ${seen ? `<div class="seen ${seen.plate ? '' : 'none'}"><b>${seen.plate ? esc(seen.plate) : t('cam_none')}</b><span>${t('cam_seen', { l: seen.label === 'none' ? t('label_none') : t('label_car', { n: seen.label.replace('car', '') }), c: Math.round(seen.confidence * 100) })}</span><div class="bar"><i style="width:${Math.round(seen.confidence * 100)}%;background:${seen.confidence >= .8 ? 'var(--ok)' : 'var(--amber)'}"></i></div></div>` : ''}</div>`;
  return camCard + `<div class="card stack"><p class="h3" style="margin:0">${t('gate')}</p>
      <input id="g-plate" class="plate-in" autocomplete="off" autocapitalize="characters" spellcheck="false" placeholder="AA-001-AA" aria-label="${t('plate')}">
      <div class="grid2"><button type="button" class="btn pri" data-act="enter">${t('enter')}</button><button type="button" class="btn ghost" data-act="exit">${t('exit')}</button></div>${banner}</div>
    <details id="guest" ${guestOpen ? 'open' : ''}><summary>${t('add_guest')}</summary><div class="stack"><p class="mut" style="margin-top:-6px">${t('guest_or_driver')}</p>
      <label class="field" for="r-plate">${t('plate')}<input id="r-plate" autocomplete="off" autocapitalize="characters" spellcheck="false"></label>
      <label class="field" for="r-name">${t('guest_name')}<input id="r-name" autocomplete="off"></label>
      <label class="field" for="r-spot">${t('spot')}<select id="r-spot"><option value="">${t('auto_spot')}</option>${free.map(s => `<option value="${s.id}">${s.id}${s.type === 'vip' ? ' · VIP' : ''}</option>`).join('')}</select></label>
      <button type="button" class="btn acc full" data-act="register">${t('register')}</button></div></details>
    <div class="card"><div class="between" style="align-items:center"><p class="h3" style="margin:0">${t('inside')}</p><span class="badge">${S.parked_list.length}</span></div><div>${inside}</div></div>
    <details><summary>${t('journal')}</summary><div>${feed()}</div></details>`;
}
function forecastCard() {
  const rows = S.prices_tomorrow || [], o = S.opt || {};
  if (!rows.length) return '';
  const maxP = 3, bars = rows.map((r, i) => {
    const load = Math.min(1, r.forecast / 40), after = (o.load_after || [])[i] ?? load;
    return `<div class="fc-col" title="${pad(r.hour)}:00"><b class="fc-p ${r.price > r.base ? 'up' : r.price < r.base ? 'down' : ''}">${dec(r.price.toFixed(1))}</b><div class="fc-bar"><i class="fc-before" style="height:${load * 100}%"></i><i class="fc-after" style="height:${after * 100}%"></i></div><span>${r.hour}</span></div>`;
  }).join('');
  return `<div class="card"><div class="between" style="align-items:center"><p class="h3" style="margin:0">${t('fc_title')}</p>
      <button type="button" class="tgl ${S.dynamic ? 'on' : ''}" data-act="dyn" aria-pressed="${S.dynamic}"><span></span>${t('dyn_on')}</button></div>
    <p class="mut" style="margin:4px 0 12px">${t('fc_sub')}</p>
    <div class="fc scroll">${bars}</div>
    <div class="row mt8" style="display:flex;gap:12px;flex-wrap:wrap;font-size:13px;color:var(--mut)"><span><i class="dot" style="background:color-mix(in srgb,var(--ink) 16%,transparent)"></i> ${t('fc_load')} (${t('base_price')})</span><span><i class="dot" style="background:var(--acc)"></i> ${t('fc_load')} (AI)</span><span>₾ ${t('fc_price')}</span></div>
    <div class="between mt12" style="align-items:center"><p class="mut" style="font-size:13px">${t('fc_mae', { m: dec(String(o.mae)), k: o.k, n: o.trained_on })}</p><button type="button" class="btn sm ghost" data-act="recompute">${t('recompute')}</button></div></div>`;
}
function adminView() {
  const s = sel && S.spots.find(x => x.id === sel);
  const arr = S.arrivals.map(a => `<div class="li"><div><span class="plate">${esc(a.plate)}</span><small>${esc(a.spot_id)} · ${hm(a.arrived_at)}</small></div>${a.created_by === 'guard' ? `<span class="badge">${t('guest')}</span>` : diffBadge(a.eta_at, a.arrived_at)}</div>`).join('') || `<p class="empty">${t('no_arrivals')}</p>`;
  return `<div class="kpis">
      <div class="kpi hl"><span>${t('k_load')}</span><b>${pct(S.load)}%</b><div class="meter"><i style="width:${pct(S.load)}%"></i></div></div>
      <div class="kpi"><span>${t('k_rev')}</span><b>${money(S.revenue)}</b></div>
      <div class="kpi"><span>${t('k_hold')}</span><b>${S.counts.hold}</b></div>
      <div class="kpi"><span>${t('k_parked')}</span><b>${S.counts.parked}</b></div></div>
    <div class="card stack"><p class="h3" style="margin:0">${t('demo_time')}</p>
      <div class="seg3">${[1, 10, 60].map(v => `<button type="button" class="${S.speed === v ? 'on' : ''}" data-speed="${v}">×${v}</button>`).join('')}</div>
      <div class="grid2"><button type="button" class="btn sm" data-act="jump">+15 ${t('min')}</button><button type="button" class="btn sm ghost" data-act="reset">${t('restart')}</button></div>
      <button type="button" class="btn acc full" data-act="demo">${t('demo_prep')}</button></div>
    <div class="card"><p class="h3">${t('spot_type')}${s ? ' · <span style="color:var(--acc)">' + s.id + '</span>' : ''}</p>${s ? `<div class="opts four">${['regular', 'vip', 'staff', 'disabled'].map(v => `<button type="button" class="opt ${s.type === v ? 'on' : ''}" data-type="${v}">${t('t_' + v)}</button>`).join('')}</div>` : `<p class="mut">${t('tap_spot')}</p>`}</div>
    ${forecastCard()}
    <div class="card"><div class="between" style="align-items:center"><p class="h3" style="margin:0">${t('exp_title')}</p><span class="badge">${t('exp_total', { n: dec((Math.round(S.expected_arrivals * 10) / 10).toString()) })}</span></div><p class="mut" style="margin:2px 0 8px">${t('exp_sub')}</p>
      <div>${S.holds.map(h => { const p = Math.round((1 - h.p_noshow) * 100); return `<div class="li"><div><span class="plate">${esc(h.plate)}</span><small>${esc(h.spot)} · ${h.minutes} ${t('min')}</small></div><div class="prob"><span class="bar"><i style="width:${p}%;background:${p >= 60 ? 'var(--ok)' : p >= 35 ? 'var(--amber)' : 'var(--bad)'}"></i></span><b>${p}%</b></div></div>`; }).join('') || `<p class="empty">${t('no_holds')}</p>`}</div></div>
    <div class="card"><p class="h3">${t('arrivals')}</p><div>${arr}</div></div>
    <details><summary>${t('drivers_rel')}</summary><div>${S.users.map(u => `<div class="li"><div><span class="plate">${esc(u.name)}</span><small>${esc(u.plate)} · ${u.reliability.shows}✓ ${u.reliability.no_shows}✕ ${u.reliability.late}⏱</small></div><span class="badge ${u.reliability.score >= 85 ? 'ok' : u.reliability.score < 72 ? 'bad' : ''}">${u.reliability.score}%</span></div>`).join('')}</div></details>
    <details><summary>${t('tariffs')}</summary><div><div class="tariffs">${S.tariffs.map(x => `<label class="field" for="tf-${x.id}">${pad(x.start_h)}:00–${pad(x.end_h)}:00<input id="tf-${x.id}" type="number" inputmode="decimal" step="0.1" min="0" value="${x.price}"></label>`).join('')}</div><button type="button" class="btn pri full" data-act="tariffs">${t('save')}</button></div></details>
    <details><summary>${t('journal')}</summary><div>${feed(20)}</div></details>`;
}

/* render: a new screen fades in; the same screen only patches live numbers,
   so a finger on a button is never interrupted by the 1-second refresh. */
let lastKey = '', lastHtml = '';
function render(force) {
  if (!S) return;
  $('clock').innerHTML = `${hm(S.now)}${S.speed !== 1 ? `<small>×${S.speed}</small>` : ''}`;
  syncSpots();
  const panel = $('panel');
  if (role === 'driver') {
    const [key, inner] = driverView(), html = `<div class="sheet">${inner}</div>`;
    if (key !== lastKey || force && html !== lastHtml) {
      panel.innerHTML = html;
      if (key !== lastKey) panel.firstElementChild.classList.add('enter');
      lastKey = key; lastHtml = html; return;
    }
    if (html === lastHtml) return;
    const tpl = document.createElement('template'); tpl.innerHTML = html;
    tpl.content.querySelectorAll('[data-k]').forEach(n => { const o = panel.querySelector(`[data-k="${n.dataset.k}"]`); if (o && o.innerHTML !== n.innerHTML) o.innerHTML = n.innerHTML; });
    lastHtml = html; return;
  }
  const html = role === 'guard' ? guardView() : adminView();
  if (html === lastHtml && !force) return;
  const keep = {}, act = document.activeElement?.id;
  panel.querySelectorAll('input, select').forEach(e => { if (e.id) keep[e.id] = e.value; });
  panel.innerHTML = html;
  if (lastKey !== role) { [...panel.children].forEach((c, i) => { c.classList.add('enter'); c.style.animationDelay = i * 35 + 'ms'; }); lastKey = role; }
  lastHtml = html;
  for (const [id, v] of Object.entries(keep)) { const e = $(id); if (e) e.value = v; }
  if (act && $(act)) $(act).focus();
  const gd = $('guest'); if (gd) gd.addEventListener('toggle', () => { guestOpen = gd.open; });
  const slot = $('camSlot'); if (slot && camState.stream && camVideo.parentNode !== slot) slot.appendChild(camVideo);
  const cf = $('camFile'); if (cf) cf.onchange = () => { const f = cf.files[0]; if (!f) return; const r = new FileReader(); r.onload = () => scan('enter', r.result); r.readAsDataURL(f); cf.value = ''; };
}
function applyChrome() {
  document.documentElement.lang = lang;
  document.body.className = 'r-' + role;
  document.querySelector('meta[name=theme-color]').content = getComputedStyle(document.documentElement).getPropertyValue('--bg').trim();
  document.querySelectorAll('[data-i18n]').forEach(e => e.textContent = t(e.dataset.i18n));
  $('roleChip').textContent = t('role_' + role);
  $('menuBtn').setAttribute('aria-label', t('settings'));
  $('zIn').setAttribute('aria-label', t('zoom_in')); $('zOut').setAttribute('aria-label', t('zoom_out')); $('zFocus').setAttribute('aria-label', t('focus'));
  for (const b of document.querySelectorAll('#roleSeg button')) b.classList.toggle('on', b.dataset.role === role);
  for (const b of document.querySelectorAll('#langSeg button')) b.classList.toggle('on', b.dataset.lang === lang);
  for (const b of document.querySelectorAll('#themeSeg button')) b.classList.toggle('on', b.dataset.theme === document.documentElement.dataset.theme);
  $('userRow').hidden = role !== 'driver';
  if (S) $('user').innerHTML = S.users.map(u => `<option value="${u.id}" ${u.id === userId ? 'selected' : ''}>${esc(u.name)} · ${esc(u.plate)}</option>`).join('');
  lastKey = ''; lastHtml = '';
  drawMap(); render(true);
  requestAnimationFrame(() => { const r = svg.getBoundingClientRect(); vw = r.width || 1; vh = r.height || 1; clampCam(); applyCam(); });
}

let firstLoad = true;
async function refresh() {
  try {
    const next = await (await fetch('/api/state?user_id=' + userId)).json();
    const hadMine = S && S.spots.find(s => s.mine)?.id;
    next.spots.forEach(s => { s.pts = s.pts.map(turn); });
    S = next;
    if (firstLoad) {
      firstLoad = false; applyChrome();
      const mine = S.spots.find(s => s.mine);
      requestAnimationFrame(() => { cam.w = startW(); cam.cx = -1e9; clampCam(); applyCam(); if (mine && role === 'driver') focusSpot(mine.id); });
      return;
    }
    render();
    const mine = S.spots.find(s => s.mine)?.id;
    if (role === 'driver' && mine && mine !== hadMine) focusSpot(mine);
  } catch (e) {}
}

/* sheet height feeds the floating controls and the camera limits */
new ResizeObserver(() => { document.documentElement.style.setProperty('--sheet-h', $('panel').offsetHeight + 'px'); clampCam(); applyCam(); }).observe($('panel'));

/* menu */
const openMenu = on => {
  $('menu').classList.toggle('on', on); $('scrim').classList.toggle('on', on);
  if (on) { $('menu').removeAttribute('inert'); setTimeout(() => $('menuClose').focus(), 50); } else { $('menu').setAttribute('inert', ''); $('menuBtn').focus(); }
};
$('menuBtn').onclick = () => { haptic(); openMenu(true); };
$('menuClose').onclick = $('scrim').onclick = () => openMenu(false);
addEventListener('keydown', e => { if (e.key === 'Escape' && $('menu').classList.contains('on')) openMenu(false); });
$('roleSeg').onclick = async e => { const b = e.target.closest('button'); if (!b) return; haptic(); role = b.dataset.role; store.set('cu-role', role); sel = null; gateResult = null; if (role === 'guard') await camStatus(); applyChrome(); };
$('langSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; lang = b.dataset.lang; store.set('cu-lang', lang); applyChrome(); };
$('themeSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; document.documentElement.dataset.theme = b.dataset.theme; store.set('cu-theme', b.dataset.theme); applyChrome(); };
$('user').onchange = e => { userId = +e.target.value; store.set('cu-user', userId); sel = null; firstLoad = true; refresh(); };

/* panel actions */
$('panel').addEventListener('submit', e => { if (e.target.id === 'askForm') { e.preventDefault(); ask($('ask').value); } });
$('panel').addEventListener('click', async e => {
  const b = e.target.closest('button'); if (!b) return;
  const me = S.users.find(u => u.id === userId);
  const a = b.dataset.act;
  if (b.dataset.eta !== undefined) { haptic(); eta = b.dataset.eta ? +b.dataset.eta : null; render(true); return; }
  if (a === 'close') { sel = null; eta = null; syncSpots(); drawRoute(); render(true); return; }
  if (a === 'best') { getBest(); return; }
  if (b.dataset.zone) { flyZone(b.dataset.zone); return; }
  if (b.dataset.alt) { pickSpot(b.dataset.alt); return; }
  haptic();
  if (a === 'book') { const j = await api('/api/book', { user_id: userId, spot_id: sel, eta }); if (j.ok) { sel = null; eta = null; best = null; drawRoute(); } }
  else if (a === 'cancel') await api('/api/cancel', { user_id: userId });
  else if (a === 'ack') { seenReceipt = +b.dataset.bid; store.set('cu-receipt', seenReceipt); }
  else if (a === 'enter' || a === 'exit') {
    const plate = $('g-plate').value.trim(); if (!plate) { $('g-plate').focus(); return; }
    const j = await api(a === 'enter' ? '/api/gate/enter' : '/api/gate/exit', { plate });
    if (j.ok) {
      gateResult = { kind: a, ...j.result };
      if (a === 'enter' && !j.result.open && j.result.reason === 'no_booking') { guestOpen = true; render(true); $('r-plate').value = plate.toUpperCase(); $('r-name').focus(); return; }
    }
  }
  else if (a === 'confirm' && gateResult) {
    if (gateResult.kind === 'exit') { const j = await api('/api/gate/exit', { plate: gateResult.plate }); if (j.ok) gateResult = { kind: 'exit', ...j.result }; }
    else { const j = await api('/api/gate/enter', { plate: gateResult.plate, confidence: gateResult.confidence, confirmed: true }); if (j.ok) gateResult = { kind: 'enter', ...j.result }; }
  }
  else if (a === 'camon') { await camOn(); return; }
  else if (a === 'scan-in' || a === 'scan-out') { await scan(a === 'scan-in' ? 'enter' : 'exit'); return; }
  else if (a === 'topup') { await api('/api/topup', { user_id: userId, amount: 10 }); }
  else if (a === 'dyn') { await api('/api/admin/dynamic', { on: !S.dynamic }); }
  else if (a === 'recompute') { const j = await api('/api/admin/recompute'); if (j.ok) toast(t('ev_recompute')); }
  else if (b.dataset.exit) { const j = await api('/api/gate/exit', { plate: b.dataset.exit }); if (j.ok) gateResult = { kind: 'exit', ...j.result }; }
  else if (a === 'register') {
    const plate = $('r-plate').value.trim(); if (!plate) { $('r-plate').focus(); return; }
    const j = await api('/api/guard/register', { plate, name: $('r-name').value.trim(), spot_id: $('r-spot').value || null });
    if (j.ok) { gateResult = { kind: 'enter', ...j.result }; guestOpen = false; $('r-plate').value = ''; $('r-name').value = ''; sel = null; }
  }
  else if (b.dataset.speed) await api('/api/admin/clock', { speed: +b.dataset.speed });
  else if (a === 'jump') await api('/api/admin/clock', { jump: 15 });
  else if (a === 'demo') { const j = await api('/api/admin/demo'); if (j.ok) { seenReceipt = 0; store.set('cu-receipt', 0); sel = null; best = null; chat = null; gateResult = null; toast(t('demo_ready')); } }
  else if (a === 'reset') { await api('/api/admin/reset'); seenReceipt = 0; store.set('cu-receipt', 0); sel = null; }
  else if (b.dataset.type) await api('/api/admin/spot', { spot_id: sel, type: b.dataset.type });
  else if (a === 'tariffs') { const j = await api('/api/admin/tariffs', { tariffs: S.tariffs.map(x => ({ id: x.id, price: $('tf-' + x.id).value })) }); if (j.ok) toast(t('saved')); }
  await refresh(); render(true);
  if (b.dataset.type) drawMap();
});

camStatus().then(() => { refresh(); setInterval(refresh, 1000); setInterval(() => { if (role === 'guard' && !(camState.status && camState.status.ready)) camStatus(); }, 4000); });
}
