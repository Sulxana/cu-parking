// CU Parking front end — mobile-first. Views: driver, security, admin.
{
const $ = id => document.getElementById(id);
const store = {
  get(k, d) { try { return localStorage.getItem(k) ?? d } catch (e) { return d } },
  set(k, v) { try { localStorage.setItem(k, v) } catch (e) {} },
};
/* the role and the demo driver belong to this tab (sessionStorage), so a driver tab and an admin tab
   can be open side by side and keep their roles after a reload; a new tab starts with the last ones used */
const tabStore = {
  get(k, d) { try { return sessionStorage.getItem(k) ?? store.get(k, d) } catch (e) { return store.get(k, d) } },
  set(k, v) { try { sessionStorage.setItem(k, v) } catch (e) {} store.set(k, v); },
};
let lang = store.get('cu-lang', 'ka');
let role = tabStore.get('cu-role', 'driver');
let userId = +tabStore.get('cu-user', '1');
const fromCode = /^\?u=(\d{1,6})$/.exec(location.search);      // a driver's own QR code: open the app as this driver
if (fromCode) { role = 'driver'; userId = +fromCode[1]; history.replaceState(null, '', '/'); }      // later changes in the menu survive a reload
tabStore.set('cu-role', role); tabStore.set('cu-user', userId);      // fix them for this tab
let seenReceipt = +store.get('cu-receipt', '0');
let S = null, sel = null, eta = null, guestOpen = false, busy = false, laneSeen = 0;
let wallet = false; // the balance card is open
let pv = null;     // promise sheet: { move, q: quote, loading, err, custom, tmr }
let best = null;   // ranked best spots from the Search module (A*)
let chat = null;   // last NLP answer
let askGone = null;     // the guard pressed "this car is not here any more": its plate, until they confirm
let askCancel = false; // "cancel" was pressed once: the card asks if it is meant
let lowBal = null;     // { need }: the booking was refused because of the balance
let adminTab = tabStore.get('cu-tab', 'now');
let camState = { status: null, stream: null, seen: null, busy: false };   // camera (neural network)
const camVideo = Object.assign(document.createElement('video'), { autoplay: true, muted: true, playsInline: true });
camVideo.className = 'cam-video';
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const haptic = () => { try { if (navigator.userActivation?.hasBeenActive) navigator.vibrate?.(8) } catch (e) {} };

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const t = (k, p = {}) => (I18N[lang][k] ?? k).replace(/\{(\w+)\}/g, (_, n) => esc(p[n]));
const money = v => (Math.round((+v || 0) * 100 + 1e-6) / 100).toFixed(2).replace('.', lang === 'ka' ? ',' : '.') + '\u00a0₾';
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

/* every request goes through here; without a connection the answer is an ordinary refusal, not a dead button */
async function post(path, body) {
  try { return await (await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) })).json(); }
  catch (e) { return { ok: false, error: 'offline' }; }
}
async function api(path, body) {
  const j = await post(path, body);
  if (j.ok === false && !String(j.error).startsWith('late_unsafe')) toast(I18N[lang]['e_' + j.error] || t('e_generic'));
  return j;
}
let toastTimer;
/* t() returns safe HTML; a toast is plain text, so its entities are turned back ("&gt;99%" -> ">99%") */
const plain = s => String(s).replace(/&(amp|lt|gt|quot|#39);/g, (_, e) => ({ amp: '&', lt: '<', gt: '>', quot: '"', '#39': "'" }[e]));
function toast(msg) { const el = $('toast'); el.textContent = plain(msg); el.classList.add('on'); clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove('on'), 2400); }

/* =====================================================================
   Map: an SVG whose viewBox is the camera. Pan, pinch, wheel, double-tap,
   inertia and animated fly-to. World units are decimetres.
   ===================================================================== */
const svg = $('map');
/* The yard is 17 m x 94 m. On a wide screen it is turned a quarter left (north on the left, the street
   on top), whenever that makes it bigger: ROT switches the world box, D() maps yard -> screen coordinates. */
const WORLD_P = { x: -48, y: -46, w: 245, h: 1000 }, WORLD_L = { x: -46, y: -197, w: 1000, h: 245 };
let ROT = false, WORLD = WORLD_P;
const D = p => ROT ? [p[1], -p[0]] : p;
const MIN_W = 55;
const cam = { cx: 75, cy: 200, w: WORLD.w };
let vw = 1, vh = 1, anim = null, spotEls = {};

const topInset = () => (role === 'driver' && isPhone()) ? 64 : 0;                       // floating header over the map
const bottomInset = () => sheetOn() ? Math.max(0, $('panel').offsetHeight - (folded ? foldRange() : 0)) : 0;   // bottom sheet over the map: where it comes to rest
const camH = (w = cam.w) => w * vh / vw;
const maxW = () => Math.max(WORLD.w, (WORLD.h + 60) * vw / (vh - topInset() - bottomInset() || vh)) * 1.02;

function clampCam(c = cam) {
  c.w = Math.min(Math.max(c.w, MIN_W), maxW());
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
  cam.w = Math.min(Math.max(cam.w * f, MIN_W), maxW());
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
  const c0 = spotCenter(id); if (!c0) return;
  const c = D(c0);
  const w = zoom ? Math.min(cam.w, Math.max(150, vw / 2.4)) : cam.w, h = camH(w);
  const visMid = (topInset() + (vh - topInset() - bottomInset()) / 2) / vh;  // centre of the visible strip
  flyTo({ cx: c[0], cy: c[1] - (visMid - .5) * h, w });
}
/* the free part of the map changed: glide to the nearest allowed view, unless the map is already on its way */
function calmCam() {
  if (anim || firstLoad) { if (!anim) { clampCam(); applyCam(); } return; }
  const to = clampCam({ ...cam });
  if (Math.abs(to.cx - cam.cx) + Math.abs(to.cy - cam.cy) + Math.abs(to.w - cam.w) > .5) flyTo({}, 320);
}
function fitAll() { flyTo({ w: maxW(), cy: WORLD.y + WORLD.h / 2 }); }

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
function wantRot() {
  if (isPhone()) return false;
  const sp = Math.min(vw / WORLD_P.w, vh / WORLD_P.h), sl = Math.min(vw / WORLD_L.w, vh / WORLD_L.h);
  return sl > sp * 1.1;
}
function orient() {
  const r = wantRot();
  if (r === ROT) return false;
  ROT = r; WORLD = ROT ? WORLD_L : WORLD_P;
  drawMap();
  cam.w = maxW(); cam.cx = WORLD.x + WORLD.w / 2; cam.cy = WORLD.y + WORLD.h / 2;
  return true;
}
new ResizeObserver(() => { const r = svg.getBoundingClientRect(); vw = r.width || 1; vh = r.height || 1; orient(); clampCam(); applyCam(); }).observe($('mapwrap'));

/* drawing */
const R = (cls, x, y, w, h, ex = '') => `<rect class="${cls}" x="${x}" y="${y}" width="${w}" height="${h}" ${ex}/>`;
const LBL = {
  ka: { bld: 'კავკასიის უნივერსიტეტი', annex: 'მიშენება', gate: 'ჭიშკარი', tech: 'ტექ. ნაგებობა', street: 'ახვინძის შესახვევი', n: 'ჩ' },
  en: { bld: 'Caucasus University', annex: 'Annex', gate: 'Gate', tech: 'Technical', street: 'Akhvindzis Lane', n: 'N' },
};
/* text rotation: as drawn in portrait, or upright when the whole map is turned a quarter left */
const TR = (deg, x, y) => `transform="rotate(${ROT ? 90 : deg} ${x} ${y})"`;
function drawBase() {
  const L = LBL[lang];
  let h = R('m-bg', -3000, -2000, 6000, 5000);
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
  h += `<g transform="translate(167 427)"><rect class="m-gate-pill" x="-17" y="-34" width="34" height="68" rx="17"/><text class="m-gate-txt" ${TR(-90, 0, 0)} text-anchor="middle" dominant-baseline="central">${L.gate}</text></g>`;
  h += `<text class="m-lbl" x="-22" y="460" text-anchor="middle" ${TR(-90, -22, 460)}>${L.bld}</text>`;
  h += `<text class="m-lbl" x="28" y="444" text-anchor="middle" ${TR(-90, 28, 444)}>${L.annex}</text>`;
  h += `<text class="m-lbl" x="148" y="706" text-anchor="middle" ${TR(-90, 148, 706)}>${L.tech}</text>`;
  h += `<text class="m-lbl" x="188" y="${ROT ? 470 : 200}" text-anchor="middle" ${TR(-90, 188, ROT ? 470 : 200)}>${L.street}</text>`;
  h += `<text class="m-lbl" x="188" y="-20" text-anchor="middle" style="font-weight:800" ${TR(0, 188, -20)}>${ROT ? '←' : '↑'} ${L.n}</text>`;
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
  // label and tag of a spot: one above the other on screen, whichever way the map is turned
  const at = (cx, cy, up) => ROT ? [cx + up, cy] : [cx, cy - up];
  svg.innerHTML = `<g ${ROT ? 'transform="rotate(-90)"' : ''}><g>${drawBase()}</g><g id="route"></g><g id="spots">${S.spots.map(s => {
    const pts = s.pts.map(q => q.join(',')).join(' ');
    const [cx, cy] = spotCenter(s.id);
    const word = s.type === 'vip' ? 'VIP' : s.type === 'disabled' ? '♿' : s.type === 'staff' ? 'STAFF' : '';
    const [tx, ty] = at(cx, cy, s.type === 'disabled' ? -9 : -8), [ix, iy] = at(cx, cy, word ? 3 : 0);
    const tag = word ? `<text class="stag ${s.type === 'disabled' ? 'dis' : 'vip'}" x="${tx}" y="${ty}" ${ROT ? TR(0, tx, ty) : ''}>${word}</text>` : '';
    return `<g class="spot" data-id="${s.id}" tabindex="0" role="button"><polygon class="hit" points="${pts}"/><polygon class="ring" points="${pts}"/><polygon class="bay" points="${pts}"/>${carShape(s)}<text class="sid" x="${ix}" y="${iy}" ${ROT ? TR(0, ix, iy) : ''}>${s.id}</text>${tag}</g>`;
  }).join('')}</g></g><g id="soon"></g>`;
  spotEls = {}; lastSoon = null; lastRoute = '';
  svg.querySelectorAll('.spot').forEach(el => spotEls[el.dataset.id] = el);
  syncSpots(); drawRoute();
}
/* ML departure forecast on the map: "≈10:52" over cars that will probably leave within 45 minutes.
   Shown to the guard and the admin, and to a driver when the yard is full for them or a promise is being made. */
let lastSoon = null;
function drawSoon() {
  const g = $('soon'); if (!g || !S) return;
  const show = role !== 'driver' || pv || S.free_for_me === 0;
  const html = !show ? '' : S.spots.filter(s => s.leave && s.leave - S.now < 45 * 60).map(s => {
    const [cx, cy] = D(spotCenter(s.id)), txt = '≈' + hm(s.leave), w = txt.length * 5.4 + 8;
    return `<g class="soon ${s.leave_declared ? 'decl' : ''}" transform="translate(${cx} ${cy - 12})"><rect x="${-w / 2}" y="-7" width="${w}" height="14" rx="7"/><text text-anchor="middle" dominant-baseline="central">${txt}</text></g>`;
  }).join('');
  if (html !== lastSoon) { g.innerHTML = html; lastSoon = html; }
}
/* the A* routes to the chosen best spot (before booking) or to my spot (after): by car from the gate, and on
   foot (dots) from the spot to the building, around the parked cars */
let lastRoute = '';
function drawRoute() {
  const g = $('route'); if (!g) return;
  const r = (best && sel && best.find(b => b.spot === sel)) || (S && S.my && S.my.route && !pv ? { path: S.my.route, foot: S.my.foot } : null);
  if (!r || role !== 'driver') { if (lastRoute) { g.innerHTML = ''; lastRoute = ''; } return; }
  const line = q => (q || []).map(p => p.join(',')).join(' '), pts = line(r.path), foot = line(r.foot), end = r.path[r.path.length - 1];
  if (pts + foot === lastRoute) return;                // called every second: redraw only when it changes
  lastRoute = pts + foot;
  g.innerHTML = `<polyline class="route-foot" points="${foot}"/><polyline class="route-bg" points="${pts}"/><polyline class="route" points="${pts}"/><circle class="route-end" cx="${end[0]}" cy="${end[1]}" r="4"/>`;
}
async function getBest() {
  haptic();
  let j; try { j = await (await fetch('/api/best?user_id=' + userId)).json(); } catch (e) { toast(t('e_offline')); return; }
  if (!j.ok || !j.best.length) { toast(t('none_free')); return; }
  best = j.best; sel = best[0].spot; eta = null; lowBal = null;
  syncSpots(); drawRoute(); render(true);
  requestAnimationFrame(() => fitPoints(best[0].path));
}
function fitPoints(pts0) {
  const pts = pts0.map(D), xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), pad = 40;
  const x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  const visH = Math.max(.25, (vh - topInset() - bottomInset()) / vh);
  const w = Math.max(MIN_W, x1 - x0, (y1 - y0) * vw / vh / visH);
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
  const pts = zoneStats()[zone].pts.map(D), xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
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
  sel = sel === id ? null : id; eta = null; lowBal = null;
  syncSpots(); drawRoute(); render(true);
  if (sel && role === 'driver') requestAnimationFrame(() => focusSpot(sel, false));
  if (sel && role === 'guard') {                       // a car on the map: its bill; a free spot: for the car at the entrance
    const s = S.spots.find(x => x.id === sel), r = $('ad-spot');
    if (s.status === 'parked') checkPlate(s.plate);
    else if (r && [...r.options].some(o => o.value === sel)) { guestOpen = true; render(true); $('ad-spot').value = sel; $('adTo').textContent = sel; }
  }
}

/* =====================================================================
   Panels
   ===================================================================== */
function progress(m) {
  const step = Math.min(3, Math.floor(m / 15));
  return `<div class="prog" data-k="prog">${[1, 1.5, 2, 3].map((k, i) => `<div class="${i === step ? 'on' : ''}"><p><i style="width:${Math.max(0, Math.min(1, (m - i * 15) / 15)) * 100}%"></i></p><span>×${dec(k)}</span></div>`).join('')}</div>`;
}
/* the assistant is on every driver screen: before, during and after a booking */
function askBox() {
  return `<form class="ask mt12" id="askForm"><input id="ask" autocomplete="off" enterkeyhint="send" placeholder="${t(S.my && ['hold', 'parked', 'promise'].includes(S.my.status) ? 'ask_ph_active' : 'ask_ph')}" aria-label="${t('ask_ph')}"><button type="submit" class="ask-go" aria-label="${t('send')}"><svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><path d="M4 12l15-7-5 15-3-6z" fill="currentColor"/></svg></button></form>
    <div data-k="chat">${chat ? `<div class="bubble ${chat.ok ? '' : 'bad'}">${chatText(chat)}${chat.confirm === 'intent' || chat.intent === 'problem' ? '' : `<small>${t(chat.learned ? 'nlp_learned' : 'nlp_intent', { i: t('i_' + chat.intent) })}</small>`}${chat.confirm === 'cancel' ? `<div class="grid2 mt8"><button type="button" class="btn sm" data-act="nlp-yes">${t('yes_cancel')}</button><button type="button" class="btn sm ghost" data-act="nlp-no">${t('no_keep')}</button></div>` : ''}${chat.confirm === 'intent' ? `<div class="grid2 mt8">${[...chat.top.map(x => x[0]).filter(k => k !== 'other' && k !== 'problem').slice(0, 2), 'problem'].map(k => `<button type="button" class="btn sm" data-act="nlp-mean" data-i="${esc(k)}">${t('i_' + k)}</button>`).join('')}<button type="button" class="btn sm ghost" data-act="nlp-no">${t('something_else')}</button></div>` : ''}${chat.reply === 'e_low_balance' ? topupBtn() : ''}${chat.confirm === 'spot' ? `<div class="grid2 mt8"><button type="button" class="btn sm acc" data-act="nlp-spot">${t('yes_spot', { s: esc(chat.params.spot) })}</button><button type="button" class="btn sm ghost" data-act="nlp-no">${t('no_thanks')}</button></div>` : ''}${chat.confirm === 'taken' ? `<div class="grid2 mt8"><button type="button" class="btn sm acc" data-act="taken-go" data-plate="${esc(chat.params.plate || '')}">${t('taken_go')}</button><button type="button" class="btn sm ghost" data-act="nlp-no">${t('no_thanks')}</button></div>` : ''}${['promise_alt', 'promise_move'].includes(chat.confirm) && chat.params ? `<div class="grid2 mt8"><button type="button" class="btn sm acc" data-act="p-accept" ${chat.confirm === 'promise_move' ? 'data-mv="1" ' : ''}data-t="${chat.params.alt_t}">${t('yes_at', { t: when(chat.params.alt_t) })}</button><button type="button" class="btn sm ghost" data-act="nlp-no">${t('no_thanks')}</button></div>` : ''}</div>` : ''}</div>
    <div data-k="call">${S.my_call ? `<div class="callbox mt12"><span>✓ ${t('call_known', { t: hm(S.my_call) })}</span><button type="button" class="btn sm ghost" data-act="call-off">${t('call_off')}</button></div>` : ''}</div>`;
}
/* rare problems, small and last on the card: another car on my spot, or anything else -> the guard */
const minor = (...b) => `<div class="minor">${b.filter(Boolean).map(([act, txt]) => `<button type="button" class="btn text" data-act="${act}">${txt}</button>`).join('')}</div>`;
// a simulation never makes a promise certain: 399 of 400 futures is shown as ">99%", not 100%
const pctTxt = p => (p >= .995 ? '>99' : Math.round((p || 0) * 100)) + '%';
/* probability of a spot by arrival time: the curve from the Monte Carlo simulation */
function curveSvg(q) {
  const W = 320, H = 128, L = 32, R = 10, T = 10, B = 22, c = q.curve;
  const t0 = c[0].t, t1 = c[c.length - 1].t;
  const X = x => L + (W - L - R) * (x - t0) / Math.max(1, t1 - t0), Y = p => T + (H - T - B) * (1 - p);
  const d = c.map((k, i) => (i ? 'L' : 'M') + X(k.t).toFixed(1) + ' ' + Y(k.p).toFixed(1)).join(' ');
  let s = [0, .5, 1].map(p => `<line class="cg" x1="${L}" x2="${W - R}" y1="${Y(p)}" y2="${Y(p)}"/><text class="ct" x="${L - 5}" y="${Y(p) + 4}" text-anchor="end">${p * 100}%</text>`).join('');
  s += `<path class="ca" d="${d} L${X(t1)} ${Y(0)} L${X(t0)} ${Y(0)} Z"/><path class="cl" d="${d}"/>`;
  s += `<line class="cth" x1="${L}" x2="${W - R}" y1="${Y(q.theta)}" y2="${Y(q.theta)}"/><text class="ctl" x="${W - R}" y="${Y(q.theta) + 13}" text-anchor="end">${t('threshold', { p: pctTxt(q.theta) })}</text>`;
  const step = Math.max(1, Math.round(c.length / 5));
  s += c.filter((k, i) => i % step === 0).map(k => `<text class="ct" x="${X(k.t)}" y="${H - 6}" text-anchor="middle">${hm(k.t)}</text>`).join('');
  s += c.map(k => `<circle class="cp ${k.p >= q.theta ? 'ok' : ''}" cx="${X(k.t)}" cy="${Y(k.p)}" r="${k.t === q.t ? 6 : 4}" data-pt="${k.t}"><title>${hm(k.t)} · ${pctTxt(k.p)}</title></circle>`).join('');
  return `<svg class="curve" viewBox="0 0 ${W} ${H}" role="img" aria-label="${t('curve_label')}">${s}</svg>`;
}
function promiseSheet() {
  const q = pv.q;
  const head = `<div class="between" style="align-items:flex-start"><div><p class="eyebrow">${t(pv.move ? 'promise_move' : 'promise_title')}</p><p class="title md">${t('when_arrive')}</p></div><button type="button" class="ib-x" data-act="p-close" aria-label="✕"><svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg></button></div>`;
  const on = k => pv.pick === k ? 'on' : '';
  const quick = `<div class="opts four">${[20, 40, 60, 120].map(m => `<button type="button" class="opt ${on('i' + m)}" data-pin="${m}">${m < 60 ? `${m} ${t('min')}` : `${m / 60} ${t('h')}`}</button>`).join('')}</div>
    <div class="opts three mt8">${['09:00', '10:00', '11:00'].map(h => `<button type="button" class="opt ${on('t' + h)}" data-ptmr="${h}">${t('tmr_at', { t: h })}</button>`).join('')}</div>`;
  const custom = `<div class="ptime mt8"><input id="pT" type="time" step="300" value="${esc(pv.custom || '')}" aria-label="${t('own_time')}"><label class="pchk"><input id="pTmr" type="checkbox" ${pv.tmr ? 'checked' : ''}> ${t('tomorrow')}</label><button type="button" class="btn sm" data-act="p-custom">${t('look')}</button></div>`;
  let res = '';
  if (pv.loading) res = `<p class="mut mt16">${t('p_counting', { n: 400 })}</p>`;
  else if (pv.err) res = `<div class="bubble bad mt16">${esc(pv.err)}</div>${pv.low ? topupBtn() : ''}`;
  else if (q) {
    const w = q.why || {};
    const why = w.far
      ? [w.forecast != null ? `<span class="chip">${t('why_fc', { t: hm(q.t), b: w.forecast, c: w.capacity })}</span>` : '',
         `<span class="chip">${t('why_rate', { n: w.rate })}</span>`].join('')
      : [w.leaving ? `<span class="chip">${t('why_leave', { n: w.leaving, a: hm(w.first), b: hm(w.last) })}</span>` : '',
         w.noshow ? `<span class="chip">${t('why_noshow', { c: pctTxt(w.noshow.p) })}</span>` : '',
         `<span class="chip">${t('why_free', { n: w.free_now })}</span>`].join('');
    const alts = [q.nearest, q.best].filter((a, i, arr) => a && a.t !== q.t && arr.findIndex(b => b && b.t === a.t) === i)
      .map(a => `<button type="button" class="alt" data-act="p-pick" data-t="${a.t}">${hm(a.t)}<small>${pctTxt(a.p)} · ${money(a.price)}${t('per_h')}</small></button>`).join('');
    const tmr = isTmr(q.t);
    res = `<div class="pres mt16 ${q.ok ? 'ok' : 'bad'}"><p class="hero">${pctTxt(q.p)}</p><p class="pres-t"><b>${t(tmr ? 'p_tmr_at' : 'p_at', { t: hm(q.t) })}</b><span>${t(q.ok ? 'p_ok' : q.taken ? 'e_promises_full' : 'p_low', { th: pctTxt(q.theta) })}</span></p></div>
      ${q.ok ? `<button type="button" class="btn acc full mt12" data-act="p-accept" data-t="${q.t}">${t('p_accept', { t: when(q.t) })}</button>
      <p class="mut center mt8 fine">${t('p_rules', { m: S.lead_min })}</p>` : ''}
      ${alts ? `<p class="h3 mt12 tight">${t(q.ok ? 'p_alts' : 'p_alts_low')}</p><div class="alts">${alts}</div>` : (!q.ok ? `<p class="mut mt8">${t('p_none')}</p>` : '')}
      ${curveSvg(q)}
      <details class="plain" id="pWhy" ${isPhone() ? '' : 'open'}><summary>${t('p_why')}</summary><div><div class="chips why">${why}</div>
      <p class="mut mt8">${t('p_price', { p: money(q.price), t: hm(q.t) })}</p></div></details>`;
  }
  return ['psheet' + (pv.move ? 'm' : ''), `<div class="card">${head}<div class="mt12">${quick}</div>${custom}${res}</div>`];
}
/* the exit camera charges the balance by itself, so there is no "pay" button. Only when the balance is too small
   the driver chooses: top up, or cash to the guard. The amount is already shown above */
const missing = (my, me) => Math.max(0, ((my && my.status === 'parked' && my.bill) || {}).due - me.balance || 0);
function payBox(my, me) {
  if (!missing(my, me)) return '';
  const top = cls => `<button type="button" class="btn ${cls} full" data-act="w-open">${t('w_open')}</button>`;
  return `<div class="mt12 askbox stack" data-k="paybox">${my.cash_chosen
    ? `<p class="h3" style="margin:0">✓ ${t('pay_cash_on')}</p>${top('ghost')}`
    : `<div><p class="h3" style="margin:0">${t(my.at_exit ? 'pay_at_exit' : 'pay_how')}</p><p class="mut" style="margin:4px 0 0">${t('pay_low', { m: money(me.balance) })}</p></div>${top('acc')}
      <button type="button" class="btn ghost full" data-act="cash">${t('pay_cash')}</button>`}</div>`;
}
/* tap the balance at the top: add money (simulated, and it says so) */
function walletCard(me) {
  return ['wallet', `<div class="card"><div class="between" style="align-items:flex-start"><div><p class="eyebrow">${t('balance')}</p><p class="hero" data-k="bal">${money(me.balance)}</p>${missing(S.my, me) ? `<p class="mut" style="margin:2px 0 0" data-k="miss">${t('w_miss', { m: money(missing(S.my, me)) })}</p>` : ''}</div><button type="button" class="ib-x" data-act="w-close" aria-label="✕"><svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg></button></div>
    <p class="h3 mt16 tight">${t('w_how')}</p>
    <div class="opts four mt12">${[5, 10, 20, 50].map(n => `<button type="button" class="opt" data-act="topup" data-m="${n}">+${n} ₾</button>`).join('')}</div>
    <p class="mut center mt12 fine">${t('w_demo')}</p></div>`];
}
function driverView() {
  const my = S.my, me = S.users.find(u => u.id === userId) || S.users[0];
  if (wallet) return walletCard(me);
  if (pv) return promiseSheet();
  if (my && ['done', 'cancelled', 'expired'].includes(my.status) && my.id > seenReceipt && !(my.status === 'cancelled' && !my.hold_cost)) {
    const sub = my.status === 'cancelled' ? t(my.kind === 'promise' && !my.converted_at ? 'end_p_cancelled' : 'end_cancelled') : my.status === 'expired' ? t('end_expired') : my.spot_id;
    const total = (my.hold_cost || 0) + (my.park_cost || 0);
    return ['receipt' + my.id, `<div class="card"><p class="eyebrow">${t('receipt')} · ${esc(sub)}</p>
      ${my.status === 'done' ? `<div class="sum"><span>${hm(my.arrived_at)}–${hm(my.left_at)}</span><b>${durTxt(Math.floor((my.left_at - my.arrived_at) / 60))}</b></div>` : ''}
      <div class="sum"><span>${t('hold_part')}</span><b>${money(my.hold_cost)}</b></div>
      ${my.status === 'done' ? `<div class="sum"><span>${t('park_part')}</span><b>${money(my.park_cost)}</b></div>` : ''}
      <div class="sum tot"><span>${t('total')}</span><span>${money(total)}</span></div>
      <p class="mut center" style="margin:2px 0 14px">${my.free ? t('free_vip') : total > 0 ? t(my.paid_by === 'cash' ? 'paid_guard' : 'paid_balance') + ' · ' + t('paid_sim') : t('nothing_paid')}</p>
      <button type="button" class="btn pri full" data-act="ack" data-bid="${my.id}">${t('ok')}</button></div>`];
  }
  if (my && my.status === 'failed' && my.id > seenReceipt) {
    return ['failed' + my.id, `<div class="card"><p class="eyebrow">${t('p_failed_title')} · ${hm(my.eta_at)}</p>
      <p class="title" style="font-size:24px">${t('p_failed_comp', { m: money(my.compensation) })}</p>
      <p class="mut mt8">${t('p_failed_sub')}</p>
      <button type="button" class="btn pri full mt16" data-act="ack" data-bid="${my.id}">${t('ok')}</button></div>`];
  }
  if (my && my.status === 'released' && my.id > seenReceipt) {
    return ['released' + my.id, `<div class="card"><p class="eyebrow">${t('released_title')} · ${esc(my.spot_id)}</p>
      <p class="mut">${t('released_sub')}</p>
      <div class="sum mt8"><span>${t('hold_part')}</span><b>${money(my.hold_cost)}</b></div>
      <p class="mut mt8">${t('released_still')}</p>
      <button type="button" class="btn pri full mt16" data-act="ack" data-bid="${my.id}">${t('ok')}</button></div>`];
  }
  if (my && my.status === 'promise') {
    const risky = my.risk != null && my.risk < .75;
    const p = my.risk ?? my.p_accept, step = (cls, k, ts) => `<li class="${cls}"><b>${hm(ts)}</b><span>${t(k)}</span></li>`;
    return ['promise' + my.id, `<div class="card"><p class="eyebrow">${t('promise_title')}${isTmr(my.eta_at) ? ` · <b>${t('tomorrow')}</b>` : ''}</p>
      <div class="between"><p class="hero">${hm(my.eta_at)}</p><p class="hero ${risky ? 'risky' : 'good'}" data-k="risk">${pctTxt(p)}</p></div>
      <p class="mut mt8" data-k="assign">${t('p_assign_at', { t: when(my.assign_at), d: durTxt(my.minutes_to_assign) })}</p>
      <ol class="psteps mt16">${step('done', 'p_step1', my.promised_at)}${step('', 'p_step2', my.assign_at)}${step('', 'p_step3', my.eta_at)}</ol>
      ${risky ? `<div class="warnbox mt12">${t('p_risky', { p: pctTxt(my.risk) })}</div>` : ''}
      ${cancelRow(`<div class="grid2 mt16"><button type="button" class="btn sm" data-act="late" data-m="10">${t('late_btn', { m: 10 })}</button><button type="button" class="btn sm" data-act="p-move">${t('other_time')}</button></div>
      <button type="button" class="btn text full" data-act="cancel-ask">${t('p_cancel_free')}</button>`, t('cancel_q_promise'))}
      ${askBox()}</div>`];
  }
  if (my && my.status === 'hold') {
    return ['hold' + my.id, `<div class="card"><div class="between mid"><p class="eyebrow">${t('holding')}${my.kind === 'promise' ? ` · ${t('by_promise')}` : ''}</p>${my.free ? `<span class="chip acc">${t('free_vip')}</span>` : `<span class="chip acc" data-k="mult">×${dec(my.mult)}</span>`}</div>
      ${my.kept_until ? `<div class="askbox mt12" role="alert"><p class="h3 tight">${t('ask_title')}</p><p class="mut" style="margin:4px 0 10px">${t(my.kept_until > S.now ? 'ask_sub' : 'ask_over', { t: hm(my.kept_until) })}</p>
        <button type="button" class="btn acc full" data-act="late" data-m="10">${t('ask_yes', { m: 10 })}</button><button type="button" class="btn sm ghost full mt8" data-act="cancel">${t('ask_no')}</button></div>` : ''}
      <div class="between mt8"><p class="hero">${esc(my.spot_id)}</p>${my.free ? '' : `<p class="hero" data-k="cost">${money(my.live_cost)}</p>`}</div>
      ${my.free ? '' : progress(my.live_minutes + (my.held_before || 0))}
      <p class="mut mt8" data-k="exp">${t('expires', { t: hm(my.created_at + 3600) })}${my.eta_at ? ' · ' + t('eta_at', { t: hm(my.eta_at) }) : ''}</p>
      <p class="mut">${t('enter_at_gate')}</p>
      ${my.kept_until ? '' : cancelRow(`<div class="grid2 mt12"><button type="button" class="btn sm" data-act="late" data-m="10">${t('late_btn', { m: 10 })}</button><button type="button" class="btn sm ghost" data-act="cancel-ask">${t('cancel')}</button></div>`, `<span data-k="cx">${my.cancel_cost > 0 ? t('cancel_q', { s: my.spot_id, m: money(my.cancel_cost) }) : t('cancel_q_free', { s: my.spot_id })}</span>`)}
      ${askBox()}${S.my_call ? '' : minor(['call', t('call_btn')])}</div>`];
  }
  if (my && my.status === 'parked') {
    const lp = my.leave_pred;
    const moved = my.moved_at && S.now - my.moved_at < 600;
    const taken = my.can_report && takenOpen
      ? `<div class="askbox mt12"><p class="h3" style="margin:0">${t('taken_title')}</p><p class="mut" style="margin:4px 0 10px">${t('taken_sub')}</p>
          <input id="tkPlate" class="plate-in" autocomplete="off" autocapitalize="characters" spellcheck="false" placeholder="AA-001-AA" aria-label="${t('plate')}">
          <div class="grid2 mt8"><button type="button" class="btn acc" data-act="taken-go">${t('taken_go')}</button><button type="button" class="btn ghost" data-act="taken-x">${t('no_thanks')}</button></div></div>`
      : minor(my.can_report && ['taken', t('taken_btn', { s: my.spot_id })], !S.my_call && ['call', t('call_btn')]);
    return ['parked' + my.id + (takenOpen && my.can_report ? 't' : '') + (moved ? my.spot_id : ''), `<div class="card"><div class="between mid"><p class="eyebrow">${t('parked_title')} · <b>${esc(my.spot_id)}</b></p>${my.eta_at ? diffBadge(my.eta_at, my.arrived_at) : ''}</div>
      ${moved ? `<div class="banner ok mt8">${t('taken_new', { s: my.spot_id })}</div>` : ''}
      <div class="between mt8"><p class="hero" data-k="min">${dur(my.live_minutes)}</p><p class="hero" data-k="cost">${my.free ? t('pm_free') : money(my.bill ? my.bill.due + (my.bill.paid || 0) : my.live_cost + (my.hold_cost || 0))}</p></div>
      ${payBox(my, me)}
      <p class="mut mt8" data-k="rate">${my.free ? t('free_vip') : t('now_rate', { p: money(my.price_now) }) + (missing(my, me) ? '' : ' · ' + t('exit_at_gate'))}</p>
      <div class="leave mt12"><p class="h3 tight">${t('leave_q')}</p>${lp ? `<span class="mut" data-k="leave">${lp.declared ? t('leave_said', { t: hm(lp.median) }) : t('leave_pred', { t: hm(lp.median) })}</span>` : ''}</div>
      <div class="opts four mt8">${[30, 60, 120, 180].map(m => `<button type="button" class="opt" data-act="leave" data-in="${m}">${m < 60 ? `${m} ${t('min')}` : `${m / 60} ${t('h')}`}</button>`).join('')}</div>
      ${askBox()}${taken}</div>`];
  }
  if (sel) {
    const s = S.spots.find(x => x.id === sel);
    const head = `<div class="between" style="align-items:flex-start"><div><p class="eyebrow">${t('z_' + s.zone)}${s.type !== 'regular' ? ' · ' + t('t_' + s.type) : ''}</p><p class="title">${s.id}</p></div><button type="button" class="ib-x" data-act="close" aria-label="✕"><svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg></button></div>`;
    if (s.status !== 'free') return ['busy' + s.id, `<div class="card">${head}<p class="mut mt8">${t(s.status === 'parked' ? 'taken' : 'held')}${s.leave ? ' · ' + t('leave_pred_spot', { t: hm(s.leave) }) : ''}</p><button type="button" class="btn ghost full mt12" data-act="promise">${t('promise_btn')}</button></div>`];
    if (!canBook(s)) return ['no' + s.id, `<div class="card">${head}<p class="mut mt8">${t('not_for_you')}</p></div>`];
    const b = best && best.find(x => x.spot === s.id);
    const alts = b ? best.filter(x => x.spot !== s.id).map(x => `<button type="button" class="alt" data-alt="${x.spot}">${x.spot}<small>${t('walk_m', { m: x.walk_m })}</small></button>`).join('') : '';
    const why = b ? `<div class="chips mt12"><span class="chip acc">${b === best[0] ? t('best_tag') : t('others')} · ${t('walk_m', { m: b.walk_m })}</span>${alts}</div>` : '';
    const opts = [10, 20, 30, 45, null].map(m => `<button type="button" class="opt ${eta === m ? 'on' : ''} ${m ? '' : 'word'}" data-eta="${m ?? ''}" aria-pressed="${eta === m}">${m ?? t('none')}</button>`).join('');
    const est = estimate(eta), gratis = s.type === 'vip';
    const go = lowBal && !gratis && me.balance < lowBal.need
      ? `<div class="warnbox mt16">${t('low_need', { n: money(lowBal.need), m: money(me.balance) })}</div>${topupBtn()}`
      : `<button type="button" class="btn acc full mt16" data-act="book">${t('book_btn')}</button>`;
    const total = `<div class="total mt16"><div><b>${t('est_total')}</b><small data-k="est">${gratis ? t('free_vip') : t('est_stay', { h: dec(est.hours), p: money(priceAt(S.now + (eta || 0) * 60)) })}</small></div><p class="hero" data-k="total">${gratis ? t('pm_free') : money(est.total)}</p></div>`;
    return ['spot' + s.id, `<div class="card">${head}${why}
      <p class="h3 mt16 tight">${t('arrive_in')}</p><div class="opts mt8" data-k="opts">${opts}</div>
      ${total}${go}
      <p class="mut center mt8 fine" data-k="rate">${gratis ? t('expires_60') : t('price_line', { p: money(S.hold_rate * holdMult(S.held_before)) }) + (S.held_before > 2 ? ' ' + t('held_again', { m: Math.round(S.held_before) }) : '')}</p></div>`];
  }
  const z = zoneStats(), order = ['A', 'B', 'C', 'D', 'E', 'F', 'G'];
  const zones = order.filter(k => z[k]).map(k => `<button type="button" class="zchip ${z[k].free ? '' : 'off'}" data-zone="${k}">${t('z_' + k)}<b>${z[k].free}</b></button>`).join('');
  const freeMine = Object.values(z).reduce((a, v) => a + v.free, 0);
  const star = `<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><path d="M12 2.5l2.4 6.1 6.1 2.4-6.1 2.4L12 19.5l-2.4-6.1L3.5 11l6.1-2.4z" fill="currentColor"/></svg>`;
  const clock = `<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><circle cx="12" cy="12" r="8.5" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 7.5V12l3 2" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>`;
  const top = freeMine
    ? `<div class="between mid"><p class="free-n"><b data-k="free">${freeMine}</b> ${t('free_word')}</p><p class="now-p">${me.role === 'vip' ? `<b>${t('pm_free')}</b>` : `<b data-k="price">${money(S.park_price)}</b>${t('per_h')}`}</p></div>
       ${S.hint && me.role !== 'vip' ? `<p class="hint">↓ ${t('hint_cheaper', { t: hm(S.hint.at), p: money(S.hint.price) })}</p>` : ''}
       <button type="button" class="btn acc full big mt12" data-act="best">${star}${t('best_btn')}</button>
       <button type="button" class="btn ghost full mt8" data-act="promise">${clock}${t('promise_btn')}</button>`
    : `<p class="title md">${t('lot_full_me')}</p><p class="mut mt8">${t('lot_full_sub')}</p>
       <button type="button" class="btn acc full big mt12" data-act="promise">${clock}${t('promise_btn_full')}</button>`;
  const row = (k, v) => `<div class="sum"><span>${k}</span><b>${v}</b></div>`;
  return ['pick', `<div class="card">
    ${top}
    ${askBox()}
    <details class="plain" id="more"><summary>${t('more_home')}</summary><div>
      ${freeMine ? `<div class="zones" data-k="zones">${zones}</div>` : ''}
      ${row(t('hold_part'), `<span data-k="hold">${money(S.hold_rate)}${t('per_h')}</span>`)}
      ${row(t('reliab'), me.reliability.score + '%')}
      <div class="sum mid"><span>${t('balance')} <b data-k="bal">${money(me.balance)}</b></span><button type="button" class="btn sm ghost" data-act="topup">${t('topup')}<span class="tag">${t('demo')}</span></button></div></div></details></div>`];
}
const dayOf = ts => new Date(ts * 1000).setHours(0, 0, 0, 0), daysTo = ts => Math.round((dayOf(ts) - dayOf(S.now)) / 864e5);
const isTmr = ts => daysTo(ts) === 1;
const dm = ts => { const d = new Date(ts * 1000); return pad(d.getDate()) + '.' + pad(d.getMonth() + 1); };
const when = ts => isTmr(ts) ? t('tmr_at', { t: hm(ts) }) : daysTo(ts) > 1 ? `${dm(ts)} · ${hm(ts)}` : hm(ts);                  // "tomorrow 10:00"
const topupBtn = () => `<button type="button" class="btn acc full mt8" data-act="topup">${t('pay_topup', { n: 10 })}<span class="tag">${t('demo')}</span></button>`;
/* cancelling is two taps, and the first one says what it costs */
const cancelRow = (normal, q) => !askCancel ? normal : `<div class="askbox mt12"><p class="h3 tight">${q}</p><div class="grid2 mt12"><button type="button" class="btn sm bad" data-act="cancel">${t('yes_cancel')}</button><button type="button" class="btn sm ghost" data-act="cancel-no">${t('no_keep')}</button></div></div>`;
/* the hourly price at a moment: the day's optimised prices, or the tariff table */
function priceAt(ts) {
  const d = new Date(ts * 1000), h = d.getHours(), today = d.getDate() === new Date(S.now * 1000).getDate();
  const p = S.dynamic && today && (S.prices_today || []).find(x => x.hour === h);
  if (p) return p.price;
  const r = S.tariffs.find(x => x.start_h < x.end_h ? h >= x.start_h && h < x.end_h : h >= x.start_h || h < x.end_h);
  return r ? r.price : S.park_price;
}
const holdMult = m => m < 15 ? 1 : m < 30 ? 1.5 : m < 45 ? 2 : 3;         // as in pricing.py
/* what a booking will cost in total: hold until arrival + parking for the usual stay (ML), every hour at its own price */
function estimate(etaMin) {
  const m = etaMin || 0, base = S.hold_rate, before = S.held_before;
  let hold = 0; for (let i = 0; i < Math.min(m, 60); i++) hold += base / 60 * holdMult(before + i);
  const me = S.users.find(u => u.id === userId), hours = me && me.usual_stay ? me.usual_stay / 60 : 2;
  let park = 0; const from = S.now + m * 60, mins = Math.round(hours * 60);
  for (let i = 0; i < mins; i += 5) park += priceAt(from + i * 60) / 12;
  return { total: hold + park, hours: Math.round(hours * 10) / 10 };
}
function chatText(r) {
  if (r.reply === 'nlp_price') return t('nlp_price', { p: money((r.params || {}).p) });
  const p = { ...(r.params || {}) };
  for (const k of ['zone', 'want']) if (I18N[lang]['z_' + p[k]]) p[k] = t('z_' + p[k]);
  for (const k of ['m', ...(r.reply === 'nlp_price_day' ? ['a', 'b'] : [])]) if (p[k] != null) p[k] = money(p[k]);
  if (r.reply === 'nlp_price_for') p.d = durTxt(p.d);
  if (r.reply === 'nlp_price_day') return p.a === p.b ? t('nlp_price_day_same', p) : t('nlp_price_day', { ...p, t: when(p.t) });
  if (r.reply === 'nlp_cancel_confirm' && S.my && S.my.status === 'hold') return t(S.my.cancel_cost > 0 ? 'cancel_q' : 'cancel_q_free', { s: S.my.spot_id, m: money(S.my.cancel_cost) });
  for (const k of ['t', 'a', 'alt_t', 'old_t']) if (p[k]) p[k] = when(p[k]);          // times
  for (const k of ['p', 'alt_p']) if (typeof p[k] === 'number') p[k] = pctTxt(p[k]);   // chances
  const lead = r.lecture ? t('nlp_lecture', { t: when(r.lecture), m: r.before }) + ' ' : '';      // why 11:55 and not 12:10
  if (r.reply === 'nlp_booked' && p.eta) return lead + t('nlp_booked_eta', p);
  return I18N[lang][r.reply] ? lead + t(r.reply, p) : t('e_generic');
}
async function ask(text, intent) {
  if (!text.trim()) return;
  haptic();
  const r = await post('/api/nlp', { user_id: userId, text, intent });
  if (r.error === 'offline') { toast(t('e_offline')); return; }
  chat = r;
  if (['nlp_booked', 'nlp_cancelled', 'nlp_promised', 'nlp_late', 'nlp_leave'].includes(r.reply)) toast(chatText(r));
  const i = $('ask'); if (i) i.value = '';
  await refresh(); if (chat) chat.at = myState(); render(true);
}
const myState = () => S.my ? S.my.id + S.my.status : '';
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
    const r = await post('/api/camera', { image, gate });
    camState.open = true;
    if (!r.ok) { toast(t(r.error === 'offline' ? 'e_offline' : r.error === 'bad_image' ? 'e_bad_image' : r.error === 'no_model' ? 'cam_nomodel' : 'cam_loading')); return; }
    camState.seen = r.vision;
  } finally { camState.busy = false; await refresh(); render(true); }
}
function feed(n = 12) {
  return `<ul class="feed">${S.events.slice(0, n).map(e => `<li><b>${hm(e.ts)}</b>${t('ev_' + e.kind, { ...e, total: money(e.total), cost: money(e.cost), comp: money(e.comp), unpaid: money(e.unpaid), at: e.t ? (e.kind === 'invited' ? when(e.t) : hm(e.t)) : '' })}</li>`).join('')}</ul>`;
}
/* promises the guard and the admin see: who is coming, when, how likely, and whether a spot is assigned */
function promiseRows(list) {
  return list.map(x => {
    const p = x.status === 'promise' ? (x.risk ?? x.p) : x.p, risky = x.status === 'promise' && p != null && p < .5;
    const st = x.status === 'promise' ? t('ps_wait') : x.status === 'failed' ? t('ps_failed') : x.status === 'hold' ? t('ps_spot', { s: x.spot }) : x.status === 'done' ? t('ps_out') : t('ps_in', { s: x.spot });
    return `<div class="li"><div><span class="plate">${esc(x.plate)}</span><small>${esc(x.name || '')} · ${when(x.t)} · ${st}</small></div><span class="badge ${risky || x.status === 'failed' ? 'bad' : x.status === 'promise' ? '' : 'ok'}">${x.status === 'failed' ? '✕' : p == null || x.invited ? t('invited') : pctTxt(p)}</span></div>`;
  }).join('') || `<p class="empty">${t('no_promises')}</p>`;
}
/* how a car paid: the word and the colour of its badge */
const payTag = (m, free) => free || m === 'free' ? [t('pm_free'), ''] : m === 'cash' ? [t('pm_cash'), 'ok'] : m ? [t('pm_app'), 'ok'] : [t('pm_due'), 'bad'];
const durTxt = m => m < 60 ? `${m} ${t('min')}` : `${Math.floor(m / 60)} ${t('h')} ${pad(m % 60)} ${t('min')}`;
const plateKey = s => String(s || '').toUpperCase().replace(/[^A-Z0-9]/g, '');
/* the printed barrier on the USB: nothing is shown without one */
const orderFailed = x => !!(S.barrier && S.barrier.on && x.open && x.order && S.barrier.last && S.barrier.last.id === x.order && S.barrier.last.state === 'failed');
function againBtn(x) {
  if (!S.barrier || !S.barrier.on || !x.open) return '';
  const btn = cls => `<button type="button" class="btn ${cls} full" data-act="again" data-kind="${x.kind}">${t('g_again')}</button>`;
  return orderFailed(x) ? `<div class="warnbox">${t('g_not_raised')}</div>${btn('acc')}` : btn('ghost');
}
function barrierCard() {
  const b = S.barrier || {};
  if (!b.seen || (b.ready && !b.virtual)) return '';
  return `<div class="card stack gcard ${b.virtual ? '' : 'bad'}" id="barrierBox"><p class="h3" style="margin:0">${t(b.virtual ? 'g_virtual' : 'e_gate_offline')}</p><p class="mut" style="margin:0">${t(b.virtual ? 'g_virtual_sub' : 'g_lost_sub')}</p>
    <button type="button" class="btn ghost full" data-act="virtual" data-on="${b.virtual ? '' : 1}">${t(b.virtual ? 'g_use_barrier' : 'g_go_virtual')}</button></div>`;
}
/* what the guard sees about the car at one barrier; the server decides, this only draws it */
function laneCard(x) {
  const head = (title, cls) => `<div class="between" style="align-items:center"><p class="eyebrow" style="margin:0">${t(x.kind === 'enter' ? 'enter' : 'exit')}</p><button type="button" class="ib-x" data-act="lane-x" data-kind="${x.kind}" aria-label="${t('close')}">✕</button></div>
    <p class="lane-t ${cls}">${title}</p>`;
  const who = `<div class="lane-who"><span class="plate">${esc(x.plate)}</span>${x.name ? `<b>${esc(x.name)}</b>` : ''}</div>`;
  const sum = (k, v) => `<div class="sum"><span>${k}</span><b>${v}</b></div>`;
  const near = (x.similar || []).length ? `<p class="mut" style="margin:0">${t(x.kind === 'enter' ? 'g_similar_out' : 'g_similar')}</p><div class="chips" style="flex-wrap:wrap">${x.similar.map(s => `<button type="button" class="alt" data-check="${esc(s.plate)}">${esc(s.plate)}<small>${esc(s.spot)}</small></button>`).join('')}</div>` : '';
  const why = x.why && x.why.length ? `<div class="why">${x.why.map(k => `<span class="wchip ${x.open ? 'ok' : 'bad'}">${x.open ? '✓' : '✕'} ${t('kb_' + k)}</span>`).join('')}</div>` : '';
  const card = (cls, inner) => `<div data-key="${x.kind}-${esc(x.plate)}" class="card stack gcard ${cls} ${x.n > laneSeen ? 'enter' : ''}">${inner}</div>`;
  const gateTxt = orderFailed(x) ? "" : `<span class="badge ${x.open ? 'ok' : 'bad'}">${t(x.open ? 'g_open' : 'g_closed')}</span>`;
  if (x.reason === 'confirm') return card('wait', head(t('confirm_title', { c: Math.round(x.confidence * 100) }), '') + who + `<p class="mut" style="margin:0">${t(x.kind === 'exit' ? 'r_confirm_exit' : 'r_confirm')}</p><button type="button" class="btn acc full" data-act="confirm">${t(x.kind === 'exit' ? 'g_yes_this' : 'confirm_btn')}</button>`);
  if (x.kind === 'enter') {
    if (x.open) {
      const d = x.diff == null ? '' : x.diff < -2 ? t('early', { m: -x.diff }) : x.diff > 2 ? t('late', { m: x.diff }) : t('ontime');
      return card('ok', head('✓ ' + t('g_entered'), 'ok') + who + sum(t('spot'), esc(x.spot)) + sum(t('g_in_at'), hm(x.at) + (d ? ` · ${d}` : '')) + `<div class="between" style="align-items:center">${gateTxt}<span class="mut">${t(x.kind_of === 'guest' || x.by_guard ? 'g_by_hand' : 'g_by_booking')}</span></div>` + why + againBtn(x));
    }
    if (x.reason === 'already_inside') return card('bad', head(t('r_already', { spot: x.spot }), 'bad') + who + `<button type="button" class="btn ghost full" data-check="${esc(x.plate)}">${t('g_see_bill')}</button>`);
    const title = x.reason === 'promise_wait' ? t('r_promise_wait', { t: when(x.assign_at) }) : x.reason === 'released' ? t('r_released') : t('g_no_booking');
    const free = S.spots.filter(s => s.status === 'free' && (s.type === 'regular' || s.type === 'vip'));
    const more = (label, opts, btn = '') => !opts ? '' : `<details class="plain" id="guest" ${guestOpen ? 'open' : ''}><summary>${label}</summary><div class="stack">
        <label class="field" for="ad-name">${t('guest_name')}<input id="ad-name" autocomplete="off"></label>
        <label class="field" for="ad-spot">${t('spot')}<select id="ad-spot">${opts}</select></label>${btn}</div></details>`;
    const opts = free.map(s => `<option value="${s.id}">${s.id}${s.type === 'vip' ? ' · ' + t('free_vip') : ''}</option>`).join('');
    const admit = (cls, spot) => `<button type="button" class="btn ${cls} full" data-act="admit" data-plate="${esc(x.plate)}">${t('g_admit')} · <span id="adTo">${spot}</span></button>`;
    const act = (x.odd ? `<div class="warnbox">${t('g_odd')}</div>` : '') + (x.suggest
      ? admit(x.reason === 'promise_wait' ? 'ghost' : 'acc', x.suggest) + more(t('g_more'), `<option value="">${t('auto_spot')} · ${x.suggest}</option>` + opts)
      : `<div class="fullnote">${t('g_full')}</div>` + more(t('g_vip'), opts, free.length ? admit('ghost', free[0].id) : ''));      // a free VIP spot only on purpose
    return card('wait', head(title, '') + who + near + act);
  }
  if (x.open) return card('ok', head('✓ ' + t('g_left'), 'ok') + who + `<div class="lane-money ok">${x.method === 'free' || !x.total ? t('pm_free') : money(x.total)}</div>` + sum(t('g_paid_how'), payTag(x.method, x.free)[0]) + sum(t('g_stay'), durTxt(x.minutes)) + `<div>${gateTxt}</div>` + againBtn(x));
  if (x.reason === 'not_inside') return card('bad', head(t('g_not_inside'), 'bad') + who + near);
  if (x.reason === 'already_left') return card('wait', head(t('g_already_left', { t: hm(x.t) }), '') + who + sum(t('g_paid_how'), `${money(x.paid)} · ${payTag(x.method)[0]}`) + `<p class="mut" style="margin:0">${t('g_not_twice')}</p>`);
  // a car with a bill: everything the guard needs is on this one card
  const due = x.due > 0;
  return card(due ? 'wait' : 'ok', head(due ? t('g_to_pay') : t('g_nothing_due'), due ? '' : 'ok') + who
    + `<div class="lane-money">${money(x.due)}</div>`
    + sum(t('g_in_at'), hm(x.arrived_at)) + sum(t('g_stay'), durTxt(x.minutes)) + sum(t('spot'), esc(x.spot))
    + (x.hold_cost > 0 ? sum(t('hold_part') + ' + ' + t('park_part'), `${money(x.hold_cost)} + ${money(x.park_cost)}`) : '') + (x.paid > 0 ? sum(t('g_paid_before'), money(x.paid)) : '')
    + `<div class="sum"><span>${t('g_status')}</span><span class="badge ${due ? 'bad' : 'ok'}">${due ? t(x.cash_chosen ? 'g_cash_chosen' : 'pm_due') : x.free ? t('pm_free') : t('g_paid')}</span></div>`
    + (x.changed ? `<div class="warnbox">${t('g_changed')}</div>` : '')
    + (due && x.app_user && !x.can_balance && !x.cash_chosen ? `<div class="warnbox">${t('g_low', { m: money(x.balance) })}</div>` : '')
    + (!due ? `<button type="button" class="btn acc full" data-act="let-out" data-plate="${esc(x.plate)}">${t('g_open_now')}</button>`
      : `${x.can_balance ? `<button type="button" class="btn acc full" data-act="let-out" data-pay="balance" data-plate="${esc(x.plate)}" data-due="${x.due}">${t('g_from_app')}</button>` : ''}
        <button type="button" class="btn ${x.can_balance ? 'ghost' : 'acc'} full" data-act="let-out" data-pay="cash" data-plate="${esc(x.plate)}" data-due="${x.due}">${t('g_cash_ok', { m: money(x.due) })}</button>
        <p class="mut center" style="margin:0;font-size:13px">${t('g_locked')}</p>`)
    + (!x.quote ? '' : askGone !== x.plate ? minor(['gone-ask', t('gone_btn')])
      : `<div class="askbox"><p style="margin:0">${t('gone_q', { p: esc(x.plate), s: esc(x.spot) })}</p><div class="grid2 mt12"><button type="button" class="btn sm bad" data-act="gone" data-plate="${esc(x.plate)}">${t('gone_yes')}</button><button type="button" class="btn sm ghost" data-act="gone-no">${t('no_keep')}</button></div></div>`));
}
/* cars whose plate contains what is being typed: one tap instead of typing the rest */
function typedRows() {
  const q = plateKey($('g-plate') && $('g-plate').value);
  return q.length >= 2 ? S.parked_list.filter(p => plateKey(p.plate).includes(q)).slice(0, 3).map(insideRow).join('') : '';
}
const insideRow = p => `<button type="button" class="li row" data-check="${esc(p.plate)}"><span><span class="plate">${esc(p.plate)}</span><small>${esc(p.spot_id)} · ${p.name ? esc(p.name) + ' · ' : ''}${durTxt(p.minutes)}${p.cash_chosen ? ' · ' + t('g_cash_chosen') : ''}</small></span><span class="badge ${p.due > 0 ? '' : 'ok'}">${p.free ? t('pm_free') : p.due > 0 ? money(p.due) : t('g_paid')}</span></button>`;
function guardView() {
  const cards = Object.values(S.lanes).filter(x => x.n && x.reason !== 'cleared' && !(x.open && x.age > (orderFailed(x) ? 600 : 90))).sort((p, q) => q.n - p.n).filter((x, i) => !i || !x.open || orderFailed(x)).map(laneCard).join('');     // a finished car moves to the list below
  const st = camState.status || {}, seen = camState.seen;
  const camCard = `<details id="camBox" ${camState.open || camState.stream ? 'open' : ''}><summary>${t('cam_title')}</summary><div class="stack">
      ${!st.ready ? `<p class="mut">${t(st.error === 'no_model' ? 'cam_nomodel' : 'cam_loading')}</p>` : ''}
      <div class="cam-slot ${camState.stream ? 'on' : ''}" id="camSlot">${camState.stream ? '' : `<button type="button" class="btn ghost full" data-act="camon">${t('cam_on')}</button>`}</div>
      <div class="grid2"><button type="button" class="btn pri" data-act="scan-in" ${st.ready ? '' : 'disabled'}>${t('cam_scan_in')}</button><button type="button" class="btn ghost" data-act="scan-out" ${st.ready ? '' : 'disabled'}>${t('cam_scan_out')}</button></div>
      <label class="btn sm ghost full upl" for="camFile">${t('cam_upload')}<input id="camFile" type="file" accept="image/*" capture="environment" hidden></label>
      <a class="btn sm ghost full" href="/gate" style="text-decoration:none;text-align:center">${t('gate_cam')}</a>
      ${seen ? `<div class="seen ${seen.plate ? '' : 'none'}"><b>${seen.plate ? esc(seen.plate) : t('cam_none')}</b><span>${t('cam_seen', { l: seen.label === 'none' ? t('label_none') : t('label_car', { n: seen.label.replace('car', '') }), c: Math.round(seen.confidence * 100) })}</span></div>` : ''}</div></details>`;
  const caseCards = (S.cases || []).map(c => `<div class="card"><p class="h3" style="margin:0">${t('case_title', { s: c.spot })}</p><p class="mut" style="margin:4px 0 8px">${t(c.suspects.length ? 'case_sub' : 'case_none')}</p>
      ${c.suspects.map(x => `<div class="li"><div><span class="plate">${esc(x.spot)}</span><small>${esc(x.plate)} · ${Math.round(x.p * 100)}%</small></div><div style="display:flex;gap:6px"><button type="button" class="li-btn" data-act="saw" data-case="${c.id}" data-spot="${esc(x.spot)}" data-empty="1">${t('case_empty')}</button><button type="button" class="li-btn" data-act="saw" data-case="${c.id}" data-spot="${esc(x.spot)}">${t('case_there')}</button></div></div>`).join('')}</div>`).join('');
  const calls = (S.calls || []).map(c => `<div class="card stack gcard bad"><div class="between mid"><p class="eyebrow" style="margin:0">${t('call_title')} · ${hm(c.ts)}</p>${c.spot ? `<span class="badge">${esc(c.spot)}</span>` : ''}</div>
      <div class="lane-who"><span class="plate">${esc(c.plate)}</span><b>${esc(c.name)}</b></div>${c.text ? `<p style="margin:0">${lang === 'ka' ? `„${esc(c.text)}“` : `“${esc(c.text)}”`}</p>` : ''}<button type="button" class="btn ghost full" data-act="solved" data-id="${c.id}">${t('call_solved')}</button></div>`).join('');
  const moves = S.moves.slice(0, isPhone() ? 4 : 8).map(m => `<div class="li"><div><span class="plate">${esc(m.plate)}</span><small>${t(m.kind === 'enter' ? 'enter' : 'exit')} · ${hm(m.t)} · ${esc(m.spot)}${m.name ? ' · ' + esc(m.name) : ''}</small></div>${m.kind === 'enter' ? `<span class="badge">${t(m.by_guard ? 'g_by_hand' : 'g_by_booking')}</span>` : `<span class="badge ok">${m.method === 'free' || !m.total ? t('pm_free') : `${money(m.total)} · ${payTag(m.method || 'app')[0]}`}</span>`}</div>`).join('') || `<p class="empty">${t('no_arrivals')}</p>`;
  const coming = S.promises.filter(x => x.status === 'promise' || x.status === 'hold');
  return `<div class="g-main"><form class="card stack" id="plateForm"><label class="h3" for="g-plate" style="margin:0">${t('g_plate_q')}</label>
      <div class="plate-row"><input id="g-plate" class="plate-in" autocomplete="off" autocapitalize="characters" spellcheck="false" maxlength="14" placeholder="AA-001-AA"><button type="submit" class="btn pri">${t('g_check')}</button></div>
      <div id="typed">${typedRows()}</div></form>
    ${barrierCard()}${calls}${cards}${caseCards}${isPhone() ? '' : camCard}</div>
    <div class="g-side"><details id="gInside" ${isPhone() ? '' : 'open'}><summary>${t('g_inside_q')} · ${S.parked_list.length}</summary><div id="insideRows" class="scroll-y">${S.parked_list.map(insideRow).join('') || `<p class="empty">${t('no_cars')}</p>`}</div></details>
    <div class="card"><div class="between mid"><p class="h3 tight">${t('g_moves')}</p><span class="badge">${t('g_cash_box', { m: money(S.cash.sum) })}</span></div><div>${moves}</div></div>
    ${isPhone() ? camCard : ''}
    <details id="gPromises"><summary>${t('promises_coming')} · ${coming.length}</summary><div>${promiseRows(coming)}</div></details>
    <details id="gJournal"><summary>${t('journal')}</summary><div>${feed()}</div></details></div>`;
}
function forecastCard() {
  const rows = S.prices_tomorrow || [], o = S.opt || {};
  if (!rows.length) return '';
  // the bars show the demand (it may be more than the yard has); the line is the yard: 40 spots
  const want = rows.map(r => r.demand || r.forecast), then = rows.map((r, i) => 40 * ((o.load_after || [])[i] ?? want[i] / 40));
  const top = Math.max(44, ...want, ...then) * 1.04, peak = want.indexOf(Math.max(...want));
  const bars = rows.map((r, i) => {
    const load = want[i] / top, after = then[i] / top;
    return `<div class="fc-col" title="${pad(r.hour)}:00"><b class="fc-p ${r.price > r.base ? 'up' : r.price < r.base ? 'down' : ''}">${dec(r.price.toFixed(1))}</b><div class="fc-bar" style="--cap:${40 / top * 100}%"><i class="fc-before" style="height:${load * 100}%"></i><i class="fc-after" style="height:${after * 100}%"></i></div><span>${r.hour}</span></div>`;
  }).join('');
  return `<div class="card"><div class="between" style="align-items:center"><p class="h3" style="margin:0">${t('fc_title')}</p>
      <button type="button" class="tgl ${S.dynamic ? 'on' : ''}" data-act="dyn" aria-pressed="${S.dynamic}"><span></span>${t('dyn_on')}</button></div>
    <p class="mut" style="margin:4px 0 12px">${t('fc_sub')}</p>
    <div class="fc scroll">${bars}</div>
    <div class="row mt8" style="display:flex;gap:12px;flex-wrap:wrap;font-size:13px;color:var(--mut)"><span><i class="dot" style="background:color-mix(in srgb,var(--ink) 16%,transparent)"></i> ${t('fc_load')} (${t('base_price')})</span><span><i class="dot" style="background:var(--acc)"></i> ${t('fc_load')} (AI)</span><span><i class="cap-line"></i> ${t('fc_cap')}</span><span>₾ ${t('fc_price')}</span></div>
    <p class="mt12">${want[peak] > 40 ? t('fc_peak_over', { h: pad(rows[peak].hour), n: Math.round(want[peak]), a: Math.round(then[peak]) }) : t('fc_peak', { h: pad(rows[peak].hour), n: Math.round(rows[peak].forecast), lo: rows[peak].low, hi: rows[peak].high })}</p>
    <div class="between mid mt8"><p class="mut fine">${o.mae == null ? t('fc_untested') : t('fc_mae', { m: dec(o.mae.toFixed(1)), b: dec(o.mae_base.toFixed(1)), n: o.tested })}</p><button type="button" class="btn sm ghost" data-act="recompute">${t('recompute')}</button></div></div>`;
}
/* is the stated chance true? what the system said, next to how often it really happened (simulated days) */
function calibration(c) {
  const g = c ? c.groups.filter(x => x.n >= 10) : [];
  if (!g.length) return '';
  const pc = x => Math.round(x * 100) + '%';
  return `<p class="mut" style="margin:0 0 6px">${t('cal_note', { n: c.n })}</p>
    ${g.map(x => `<div class="simrow"><div class="between"><span>${t('cal_row', { s: pc(x.said) })}</span><span class="mut">${t('cal_n', { n: x.n })}</span></div>
      <div class="simbar"><i style="width:${x.said * 100}%"></i><b>${pc(x.said)}</b></div><div class="simbar ai"><i style="width:${x.true * 100}%"></i><b>${pc(x.true)}</b></div></div>`).join('')}`;
}

/* proof of impact: the same simulated weekdays, played with today's rules and with promises */
let takenOpen = false;      // the small form 'somebody stands on my spot'
let askReset = false;       // "start again" was pressed once
let simState = { status: 'idle', result: null };
async function loadSim() { try { simState = await (await fetch('/api/sim')).json(); } catch (e) {} }
function simCard() {
  const r = simState.result, busy = simState.status === 'running';
  const head = `<p class="h3" style="margin:0">${t('sim_title')}</p>`;
  const again = `<button type="button" class="btn sm ghost full mt12" data-act="sim-run" ${busy ? 'disabled' : ''}>${t(busy ? 'sim_running' : 'sim_run')}</button>`;
  if (!r) return `<div class="card">${head}<p class="mut mt8">${t(simState.status === 'error' ? 'sim_error' : 'sim_wait')}</p>${again}</div>`;
  const c = r.classic, p = r.promises, keep = p.promised ? pctTxt(p.kept / p.promised) : null;
  const num = v => dec((Math.round(v * 10) / 10).toString());
  const row = (label, a, b, better, fmt = num) => {
    const m = Math.max(a, b) || 1, d = a ? Math.round(100 * (b - a) / a) : 0;
    const good = better === null ? '' : (b - a) * (better ? 1 : -1) > 0 ? 'ok' : b === a ? '' : 'bad';
    return `<div class="simrow"><div class="between"><span>${label}</span>${d ? `<span class="badge ${good}">${d > 0 ? '+' : '−'}${Math.abs(d)}%</span>` : ''}</div>
      <div class="simbar"><i style="width:${a / m * 100}%"></i><b>${fmt(a)}</b></div><div class="simbar ai"><i style="width:${b / m * 100}%"></i><b>${fmt(b)}</b></div></div>`;
  };
  return `<div class="card">${head}
    <p class="mut" style="margin:4px 0 10px">${t('sim_note', { d: r.days, n: r.drivers })}</p>
    <div class="row mt8" style="display:flex;gap:12px;flex-wrap:wrap;font-size:13px;color:var(--mut)"><span><i class="dot" style="background:color-mix(in srgb,var(--ink) 22%,transparent)"></i> ${t('sim_classic')}</span><span><i class="dot" style="background:var(--acc)"></i> ${t('sim_ai')}</span></div>
    ${row(t('sim_dead'), c.dead_hours, p.dead_hours, false)}
    ${row(t('sim_away'), c.away, p.away, false)}
    ${row(t('sim_served'), c.served, p.served, true)}
    ${row(t('sim_rev'), c.revenue, p.revenue, null, money)}
    <p class="mut mt12">${keep != null ? t('sim_kept', { k: keep, n: num(p.promised) }) : ''}</p>${r.calibration ? `<details class="plain" id="aCal"><summary>${t('cal_title')}</summary><div>${calibration(r.calibration)}</div></details>` : ''}${again}</div>`;
}
/* the seven directions of the course: the method, the last thing it really did in this app, and its measured
   accuracy (on data the model did not see). While a phone is used, the big screen shows each of them at work. */
function aiCard() {
  const o = S.opt || {}, a = S.ai || {}, cam = (camState.status || {}).report || {}, pr = (S.prices_tomorrow || []).map(r => r.price), h0 = S.holds[0];
  const num = v => dec((+v).toFixed(1)), fresh = x => x && S.now - x.t < 180;
  const soon = S.spots.filter(s => s.status === 'parked' && s.leave > S.now).sort((x, y) => x.leave - y.leave)[0];
  const rows = [
    ['search', 'A*', a.search && t('ai_search_v', { s: a.search.spot, w: a.search.walk }), a.search && t('ai_search_n', { c: a.search.cells, b: a.search.blind }), a.search],
    ['knowledge', 'forward chaining', a.knowledge && `${esc(a.knowledge.plate || '')} ${a.knowledge.open ? '✓' : '✕'} ${a.knowledge.why.map(k => t('kb_' + k)).join(' · ')}`, t('ai_knowledge_n', { n: a.rules }), a.knowledge],
    ['uncertainty', 'Bayes · Monte Carlo', a.uncertainty ? t('ai_uncertainty_v', { t: when(a.uncertainty.at), p: pctTxt(a.uncertainty.p) }) : h0 && t('ai_uncertainty_h', { s: esc(h0.plate), p: pctTxt(1 - h0.p_noshow) }), t('ai_uncertainty_n'), a.uncertainty],
    ['optimization', 'hill climbing', pr.length && t('ai_optimization_v', { a: num(Math.min(...pr)), b: num(Math.max(...pr)) }), o.steps && t('ai_optimization_n', { a: o.cost_before, b: o.cost_after, s: o.steps })],
    ['ml', 'k-NN', fresh(a.ml) ? t('ai_ml_seen', { s: a.ml.plate, d: durTxt(a.ml.stay) }) : soon && t('ai_ml_v', { s: soon.id, t: hm(soon.leave) }), t('ai_ml_n', { m: o.stay_mae, b: o.stay_base, l: o.mae == null ? '—' : num(o.mae), r: o.stay_real || 0 }), a.ml],
    ['nn', 'CNN · TensorFlow', a.camera && t('ai_nn_v', { s: esc(a.camera.name || a.camera.plate), p: pctTxt(a.camera.p) }), cam.cv_accuracy != null && t('ai_nn_n', { a: Math.round(cam.cv_accuracy * 100), b: Math.round(((cam.cv_scenes || {}).accuracy ?? cam.cv_accuracy) * 100), n: cam.images }), a.camera],
    ['nlp', 'logistic regression', a.nlp && t('ai_nlp_v', { s: esc(a.nlp.text), i: t('i_' + a.nlp.intent), p: pctTxt(a.nlp.p) }), o.nlp_acc != null && t('ai_nlp_n', { a: Math.round(o.nlp_acc * 100), n: o.nlp_n, s: Math.round(o.nlp_acts * 100) }), a.nlp],
  ];
  return `<div class="card wide"><p class="h3 tight">${t('ai_title')}</p><p class="mut fine">${t('ai_sub')}</p>
    <ol class="ai7">${rows.map(([k, how, live, more, x]) => `<li class="${fresh(x) ? 'fresh' : ''}"><div class="between mid"><b>${t('ai_' + k)}</b><span class="badge">${how}</span></div>
      <p>${live || `<span class="mut">${t('ai_' + k + '_try')}</span>`}</p>${more ? `<small>${more}</small>` : ''}</li>`).join('')}</ol><p class="mut fine">${t('ai_note')}</p></div>`;
}
function adminView() {
  const s = sel && S.spots.find(x => x.id === sel);
  const arr = S.arrivals.map(a => `<div class="li"><div><span class="plate">${esc(a.plate)}</span><small>${esc(a.spot_id)} · ${hm(a.arrived_at)}</small></div>${a.created_by === 'guard' ? `<span class="badge">${t('guest')}</span>` : diffBadge(a.eta_at, a.arrived_at)}</div>`).join('') || `<p class="empty">${t('no_arrivals')}</p>`;
  const tabs = `<div class="seg3 tabs" role="tablist">${['now', 'ai', 'manage'].map(k => `<button type="button" role="tab" aria-selected="${adminTab === k}" class="${adminTab === k ? 'on' : ''}" data-tab="${k}">${t('tab_' + k)}</button>`).join('')}</div>`;
  if (adminTab === 'ai') return `${tabs}${aiCard()}${forecastCard()}${simCard()}
    <details id="aRel"><summary>${t('drivers_rel')}</summary><div>${S.users.map(u => `<div class="li"><div><span class="plate">${esc(u.name)}</span><small>${esc(u.plate)} · ${u.reliability.shows}✓ ${u.reliability.no_shows}✕ ${u.reliability.late}⏱</small></div><span class="badge ${u.reliability.score >= 85 ? 'ok' : u.reliability.score < 72 ? 'bad' : ''}">${u.reliability.score}%</span></div>`).join('')}</div></details>`;
  if (adminTab === 'manage') return `${tabs}
    <div class="card stack"><p class="h3 tight">${t('demo_time')}</p>
      <button type="button" class="btn acc full" data-act="demo">${t('demo_prep')}</button>
      <button type="button" class="btn ghost full" data-act="demo" data-jury="1">${t('demo_jury')}</button>
      <div class="seg3">${[1, 10, 60].map(v => `<button type="button" class="${S.speed === v ? 'on' : ''}" data-speed="${v}">×${v}</button>`).join('')}</div>
      <div class="grid2"><button type="button" class="btn sm" data-act="jump">+15 ${t('min')}</button><button type="button" class="btn sm ghost" data-act="reset">${t(askReset ? 'restart_sure' : 'restart')}</button></div>
      <button type="button" class="tgl wide ${S.live ? 'on' : ''}" data-act="live" aria-pressed="${S.live}"><span></span>${t('live_yard')}<small>${t('live_sub')}</small></button></div>
    ${peopleCard()}
    <details id="aTariffs"><summary>${t('tariffs')}</summary><div><p class="mut" style="margin:0 0 12px">${t('tariff_note')}</p><div class="tariffs">${S.tariffs.map(x => `<div class="field"><label for="tf-${x.id}">${pad(x.start_h)}:00–${pad(x.end_h)}:00</label><div class="tf-row"><input id="tf-${x.id}" type="number" inputmode="decimal" step="0.1" min="0" value="${x.price}"><button type="button" class="tf-by ${x.manual ? 'on' : ''}" data-act="tariff-by" data-id="${x.id}" aria-pressed="${!!x.manual}">${t(x.manual ? 'tariff_hand' : 'tariff_ai')}</button></div></div>`).join('')}</div><button type="button" class="btn pri full" data-act="tariffs">${t('save')}</button></div></details>
    <div class="card"><p class="h3">${t('spot_type')}${s ? ' · <span style="color:var(--acc)">' + s.id + '</span>' : ''}</p>${s ? `<div class="opts four">${['regular', 'vip', 'staff', 'disabled'].map(v => `<button type="button" class="opt word ${s.type === v ? 'on' : ''}" data-type="${v}">${t('t_' + v)}</button>`).join('')}</div>` : `<p class="mut">${t('tap_spot')}</p>`}</div>`;
  return `${tabs}<div class="kpis">
      <div class="kpi hl"><span>${t('k_free')}</span><b>${S.counts.free}</b></div>
      <div class="kpi"><span>${t('k_hold')}</span><b>${S.counts.hold}</b></div>
      <div class="kpi"><span>${t('k_parked')}</span><b>${S.counts.parked}</b></div>
      <div class="kpi"><span>${t('k_load')}</span><b>${pct(S.load)}%</b><div class="meter"><i style="width:${pct(S.load)}%"></i></div></div>
      <div class="kpi"><span>${t('k_rev')}</span><b>${money(S.revenue)}</b></div></div>
    <div class="card"><div class="between mid"><p class="h3 tight">${t('promises_title')}</p><span class="badge">${t('theta_badge', { p: pctTxt(S.theta) })}</span></div><div>${promiseRows(S.promises)}</div></div>
    <div class="card"><div class="between mid"><p class="h3 tight">${t('exp_title')}</p><span class="badge">${t('exp_total', { n: dec((Math.round(S.expected_arrivals * 10) / 10).toString()) })}</span></div>
      <div>${S.holds.map(h => { const p = Math.round((1 - h.p_noshow) * 100); return `<div class="li"><div><span class="plate">${esc(h.plate)}</span><small>${esc(h.spot)} · ${h.minutes} ${t('min')}</small></div><div class="prob"><span class="bar"><i style="width:${p}%;background:${p >= 60 ? 'var(--ok)' : p >= 35 ? 'var(--amber)' : 'var(--bad)'}"></i></span><b>${p}%</b></div></div>`; }).join('') || `<p class="empty">${t('no_holds')}</p>`}</div></div>
    <details id="aLog" ${isPhone() ? '' : 'open'}><summary>${t('journal')}</summary><div>${feed(12)}</div></details>
    <details id="aArr"><summary>${t('arrivals')} · ${S.arrivals.length}</summary><div>${arr}</div></details>`;
}

/* who may come: drivers, their cars, VIP guests. One form; what it asks depends on what is added */
let addKind = 'driver', askRemove = null;
function peopleCard() {
  const field = (id, label, inner) => `<label class="field" for="${id}">${t(label)}${inner}</label>`;
  const text = (id, label, ex = '') => field(id, label, `<input id="${id}" autocomplete="off" maxlength="40" ${ex}>`);
  const plate = text('np-plate', 'plate', 'autocapitalize="characters" spellcheck="false" placeholder="AA-001-AA"');
  const pick = (id, label, opts) => field(id, label, `<select id="${id}">${opts.map(([v, x]) => `<option value="${v}">${esc(x)}</option>`).join('')}</select>`);
  const days = [...Array(8).keys()].map(d => [d, d === 0 ? t('today') : d === 1 ? t('tomorrow') : dm(S.now + d * 86400)]);
  const form = addKind === 'driver' ? text('np-name', 'guest_name') + plate + pick('np-role', 'd_role', ['student', 'staff', 'vip'].map(r => [r, t('d_' + r)])) + pick('np-acc', 'd_accessible', [[0, t('no')], [1, t('yes')]])
    : addKind === 'car' ? pick('np-user', 'd_driver', S.users.map(u => [u.id, u.name])) + plate
      : text('np-name', 'guest_name') + plate + pick('np-day', 'd_day', days) + field('np-time', 'd_time', '<input id="np-time" type="time" step="300" value="12:00">');
  const guests = S.promises.filter(x => x.invited && ['promise', 'hold'].includes(x.status)).map(x => `<div class="li"><div><b>${esc(x.name)}</b><small>${esc(x.plate)} · ${when(x.t)}${x.spot ? ' · ' + esc(x.spot) : ''}</small></div><button type="button" class="li-btn" data-act="uninvite" data-id="${x.id}">${t('cancel')}</button></div>`).join('');
  const drivers = S.users.map(u => `<div class="li"><div><b>${esc(u.name)}</b><small>${[u.plate, ...(u.cars || [])].map(esc).join(' · ')} · ${t('d_' + u.role)}${u.disabled ? ' · ' + t('t_disabled') : ''}</small></div><button type="button" class="li-btn" data-act="person" data-id="${u.id}" aria-expanded="${askRemove === u.id}">${askRemove === u.id ? t('close') : t('change')}</button></div>${askRemove === u.id ? `<div class="li-more">${(u.cars || []).map(p => `<button type="button" class="li-btn" data-act="car-remove" data-plate="${esc(p)}">✕ ${esc(p)}</button>`).join('')}<button type="button" class="li-btn" data-act="driver-remove" data-id="${u.id}">✕ ${t('d_remove')}</button></div>` : ''}`).join('');
  return `<details id="aPeople"><summary>${t('people')} · ${S.users.length}</summary><div>
      <div class="seg3">${['driver', 'car', 'guest'].map(k => `<button type="button" class="${addKind === k ? 'on' : ''}" data-add="${k}">${t('add_' + k)}</button>`).join('')}</div>
      <form id="addForm" class="stack mt12"><div class="add-grid">${form}</div>${addKind === 'guest' ? `<p class="mut fine" style="margin:0">${t('guest_note')}</p>` : addKind === 'car' ? `<p class="mut fine" style="margin:0">${t('car_note')}</p>` : ''}<button type="submit" class="btn acc full">+ ${t('add')}</button></form>
      ${guests ? `<p class="h3 mt16 tight">${t('guests')}</p>${guests}` : ''}<p class="h3 mt16 tight">${t('drivers')}</p>${drivers}</div></details>`;
}
async function addPerson() {
  const v = id => ($(id) ? $(id).value.trim() : ''), plate = v('np-plate');
  if ($('np-name') && !v('np-name')) { $('np-name').focus(); return; }
  if (!plate) { $('np-plate').focus(); return; }
  const j = addKind === 'driver' ? await api('/api/admin/driver', { name: v('np-name'), plate, role: v('np-role'), accessible: v('np-acc') === '1' })
    : addKind === 'car' ? await api('/api/admin/car', { user_id: +v('np-user'), plate })
      : await api('/api/admin/guest', { name: v('np-name'), plate, day: +v('np-day'), hhmm: v('np-time') });
  if (j.ok) { for (const id of ['np-name', 'np-plate']) if ($(id)) $(id).value = ''; document.activeElement?.blur(); toast(t('added')); }
  await refresh(); render(true);
}

/* render: a new screen fades in; the same screen only patches live numbers,
   so a finger on a button is never interrupted by the 1-second refresh. */
let lastKey = '', lastHtml = '', lastShape = '';
/* new contents for the panel, without losing what is being typed */
function replacePanel(html) {
  const panel = $('panel'), keep = {}, act = document.activeElement?.id, caret = document.activeElement?.selectionStart;
  const open = [...panel.querySelectorAll('details[id]')].filter(d => d.open).map(d => d.id), top = $('insideRows')?.scrollTop;
  panel.querySelectorAll('input:not([type=file]), select').forEach(e => { if (e.id) keep[e.id] = e.value; });
  panel.innerHTML = html;
  for (const [id, v] of Object.entries(keep)) { const e = $(id); if (e && !(e.tagName === 'SELECT' && ![...e.options].some(o => o.value === v))) e.value = v; }
  for (const id of open) if ($(id)) $(id).open = true;
  if (top && $('insideRows')) $('insideRows').scrollTop = top;
  if ($('adTo') && $('ad-spot') && $('ad-spot').value) $('adTo').textContent = $('ad-spot').value;
  if (act && $(act)) { $(act).focus({ preventScroll: true }); if (caret != null) try { $(act).setSelectionRange(caret, caret); } catch (e) {} }
}
/* the guard's and the administrator's screens change every second (the bills grow). Only what is different is
   changed, and every other element stays the same one: an open list of spots, a finger on a button or a
   half-typed name is not disturbed */
const keyOf = e => e.id || e.dataset?.key || '';
let waiting = false;                                       // a list somebody is choosing from was left as it is
function morph(o, n) {
  if (o.tagName === 'SELECT' && o === document.activeElement) { if (!o.isEqualNode(n)) waiting = true; return; }
  const chosen = o.tagName === 'SELECT' ? o.value : null;
  for (const a of [...o.attributes]) if (!n.hasAttribute(a.name) && !(a.name === 'open' && o.id)) o.removeAttribute(a.name);
  for (const a of n.attributes) if (o.getAttribute(a.name) !== a.value && !(a.name === 'open' && o.id)) o.setAttribute(a.name, a.value);
  if (o.id === 'camSlot' && camState.stream && o.contains(camVideo)) return;      // the live picture
  let cur = o.firstChild;
  for (const c of [...n.childNodes]) {
    const k = keyOf(c);
    let m = cur;
    if (k) while (m && keyOf(m) !== k) m = m.nextSibling;
    if (m && m.nodeName === c.nodeName && keyOf(m) === k) {
      while (cur !== m) { const next = cur.nextSibling; cur.remove(); cur = next; }
      if (m.nodeType === 1) morph(m, c); else if (m.nodeValue !== c.nodeValue) m.nodeValue = c.nodeValue;
      cur = m.nextSibling;
    } else o.insertBefore(c, cur);
  }
  while (cur) { const next = cur.nextSibling; cur.remove(); cur = next; }
  if (chosen !== null) { if ([...o.options].some(x => x.value === chosen)) o.value = chosen; else o.selectedIndex = 0; }
}
function updatePanel(html) {
  const tpl = document.createElement('template'); tpl.innerHTML = html;
  const next = $('panel').cloneNode(false); next.appendChild(tpl.content);
  waiting = false; morph($('panel'), next);
  if ($('adTo') && $('ad-spot') && $('ad-spot').value) $('adTo').textContent = $('ad-spot').value;
}
/* the card without its live values: when this changes (the lot fills up, a promise becomes risky),
   the card is drawn again; otherwise only the live values change */
function shapeOf(root) {
  const c = root.cloneNode(true);
  c.querySelectorAll('[data-k]').forEach(n => { n.innerHTML = ''; });
  const d = document.createElement('div'); d.appendChild(c);
  return d.innerHTML;
}
function render(force) {
  if (!S || (role !== 'driver' && !S.lanes)) return;       // the guard's screen waits for the guard's data
  $('clock').innerHTML = `${hm(S.now)}${S.speed !== 1 ? `<small>×${S.speed}</small>` : ''}`;
  syncSpots(); drawSoon(); drawRoute();
  const panel = $('panel'), who = S.users.find(u => u.id === userId);
  $('roleChip').innerHTML = role === 'driver' ? `<b>${esc(who ? who.name : '')}</b>${who && who.balance != null ? `<span>${money(who.balance)}</span><i aria-hidden="true">+</i>` : ''}` : t('role_' + role);
  if (role === 'driver') {
    const [key0, inner] = driverView(), key = userId + key0, html = `<div class="sheet">${inner}</div>`;
    if (key === lastKey && html === lastHtml) return;
    const tpl = document.createElement('template'); tpl.innerHTML = html;
    const shape = shapeOf(tpl.content);
    if (key !== lastKey) { panel.innerHTML = html; panel.scrollTop = 0; panel.firstElementChild.classList.add('enter'); fold(false); }
    else if (force || shape !== lastShape) replacePanel(html);
    else tpl.content.querySelectorAll('[data-k]').forEach(n => { const o = panel.querySelector(`[data-k="${n.dataset.k}"]`); if (o && o.innerHTML !== n.innerHTML) o.innerHTML = n.innerHTML; });
    lastKey = key; lastHtml = html; lastShape = shape; return;
  }
  const html = role === 'guard' ? guardView() : adminView();
  if (html === lastHtml && !force) return;
  if (force || lastKey !== role) { waiting = false; replacePanel(html); } else updatePanel(html);
  if (lastKey !== role) { panel.querySelectorAll(':scope > :not(.g-main, .g-side), .g-main > *, .g-side > *').forEach((c, i) => { c.classList.add('enter'); c.style.animationDelay = i * 35 + 'ms'; }); lastKey = role; }
  lastHtml = waiting ? '' : html;
  if (role === 'guard') laneSeen = Math.max(laneSeen, ...Object.values(S.lanes).map(x => x.n || 0));
  const gd = $('guest'); if (gd) gd.ontoggle = () => { guestOpen = gd.open; };
  const cb = $('camBox'); if (cb) cb.ontoggle = () => { camState.open = cb.open; };
  const slot = $('camSlot'); if (slot && camState.stream && camVideo.parentNode !== slot) slot.appendChild(camVideo);
  const cf = $('camFile'); if (cf) cf.onchange = () => { const f = cf.files[0]; if (!f) return; const r = new FileReader(); r.onload = () => scan('enter', r.result); r.readAsDataURL(f); cf.value = ''; };
}
/* the demo driver to be: the list changes when the administrator adds or removes somebody */
let usersKey = '';
function listUsers() {
  usersKey = S.users.map(u => u.id + u.name + u.plate).join();
  $('user').innerHTML = S.users.map(u => `<option value="${u.id}" ${u.id === userId ? 'selected' : ''}>${esc(u.name)}${u.plate ? ' · ' + esc(u.plate) : ''}</option>`).join('');
}
function applyChrome() {
  document.documentElement.lang = lang;
  document.body.className = 'r-' + role;
  document.querySelector('meta[name=theme-color]').content = getComputedStyle(document.documentElement).getPropertyValue('--bg').trim();
  document.querySelectorAll('[data-i18n]').forEach(e => e.textContent = t(e.dataset.i18n));
  document.body.classList.toggle('t-ai', role === 'admin' && adminTab === 'ai');
  $('menuBtn').setAttribute('aria-label', t('settings'));
  $('roleChip').disabled = role !== 'driver'; $('roleChip').title = role === 'driver' ? t('w_open') : '';
  $('zIn').setAttribute('aria-label', t('zoom_in')); $('zOut').setAttribute('aria-label', t('zoom_out')); $('zFocus').setAttribute('aria-label', t('focus'));
  for (const b of document.querySelectorAll('#roleSeg button')) b.classList.toggle('on', b.dataset.role === role);
  for (const b of document.querySelectorAll('#langSeg button')) b.classList.toggle('on', b.dataset.lang === lang);
  for (const b of document.querySelectorAll('#themeSeg button')) b.classList.toggle('on', b.dataset.theme === document.documentElement.dataset.theme);
  $('userRow').hidden = role !== 'driver';
  if (S) listUsers();
  lastKey = ''; lastHtml = '';
  if (!sheetOn()) settle();
  drawMap(); render(true);
  requestAnimationFrame(() => { const r = svg.getBoundingClientRect(); vw = r.width || 1; vh = r.height || 1; clampCam(); applyCam(); });
}

/* on a phone the sheet folds down to its first lines, so the whole map is free; a new screen opens it again.
   Only `transform` moves (sheet, handle and map buttons together), so it follows the finger without a new layout,
   and the map is redrawn once, when the sheet has found its place. */
const SHEET = [$('panel'), $('grab'), $('mapctl')];
let folded = false, sheetH = 0, sheetY = 0, pull = null;                 // pull = { y0, seen, trail } while a finger holds the sheet
const sheetOn = () => role === 'driver' && isPhone();
function foldRange() {                                                   // how far down the sheet can go: the main line stays
  const p = $('panel'), big = p.querySelector('.hero,.title,.free-n'), row = big && (big.closest('.between') || big);
  const keep = row ? row.getBoundingClientRect().bottom - p.getBoundingClientRect().top + p.scrollTop + 9 : 96;
  return Math.max(0, p.offsetHeight - keep - (parseFloat(getComputedStyle(p).paddingBottom) - 16 || 0));
}
const sheetNow = () => new DOMMatrixReadOnly(getComputedStyle($('panel')).transform).m42;      // also in the middle of a movement
function moveSheet(y, ms = 0) {
  sheetY = y;
  for (const el of SHEET) { el.style.transition = ms ? `transform ${ms}ms cubic-bezier(.22,.9,.3,1)` : 'none'; el.style.transform = y ? `translate3d(0,${y}px,0)` : ''; }
}
/* go to the folded or open place from wherever the sheet is now; if the card changed its height, start at the height seen before */
function settle(ms = 320) {
  const p = $('panel'), h = p.offsetHeight;
  if (!sheetOn()) { folded = false; pull = null; document.body.classList.remove('folded'); moveSheet(0); sheetH = 0; return; }
  const seen = sheetH ? sheetH - sheetNow() : h;
  if (h !== sheetH) document.documentElement.style.setProperty('--sheet-h', h + 'px');
  sheetH = h;
  if (pull) { moveSheet(h - seen); return; }
  const to = folded ? foldRange() : 0;
  moveSheet(h - seen);
  if (Math.abs(h - seen - to) > .5) { p.getBoundingClientRect(); moveSheet(to, reduced ? 0 : ms); }
  calmCam();
}
function fold(on, ms) {
  folded = on; pull = null;
  document.body.classList.toggle('folded', on && sheetOn());
  if (on && $('panel').scrollTop) $('panel').scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' });
  $('grab').setAttribute('aria-expanded', String(!on)); $('grab').setAttribute('aria-label', t(on ? 'sheet_open' : 'sheet_fold'));
  settle(ms);
}
/* the finger: the sheet moves with it, a flick decides by its speed, a slow release by the nearer end */
function pullStart(y) { const at = sheetNow(); moveSheet(at); pull = { y0: y, seen: at, max: foldRange(), trail: [[performance.now(), y]] }; }
function pullMove(y) {
  if (!pull) return;
  const want = pull.seen + y - pull.y0, m = pull.max;
  moveSheet(want < 0 ? Math.max(-40, want * .25) : want > m ? m + Math.min(30, (want - m) * .25) : want);
  pull.trail.push([performance.now(), y]);
  while (pull.trail.length > 2 && pull.trail.at(-1)[0] - pull.trail[0][0] > 90) pull.trail.shift();
}
function pullEnd() {
  if (!pull) return;
  const [t0, a] = pull.trail[0], [t1, b] = pull.trail.at(-1), rest = performance.now() - t1 > 80;
  const v = rest || t1 === t0 ? 0 : (b - a) / (t1 - t0), m = pull.max;                                        // px per ms, down is plus
  const on = Math.abs(v) > .3 ? v > 0 : sheetY > m / 2, left = Math.abs((on ? m : 0) - sheetY);
  if (on !== folded) haptic();
  fold(on, Math.round(Math.min(340, Math.max(170, Math.abs(v) > .3 ? left / Math.abs(v) * 1.6 : 280))));
}
{ let y0 = null, moved = false;
  const grab = $('grab'), panel = $('panel');
  grab.addEventListener('pointerdown', e => { if (!sheetOn()) return; y0 = e.clientY; moved = false; grab.setPointerCapture(e.pointerId); });
  grab.addEventListener('pointermove', e => {
    if (y0 == null) return;
    if (!moved && Math.abs(e.clientY - y0) > 4) { moved = true; pullStart(e.clientY); }
    if (moved) pullMove(e.clientY);
  });
  const up = () => { y0 = null; pullEnd(); };
  grab.addEventListener('pointerup', up); grab.addEventListener('pointercancel', up);
  grab.addEventListener('click', () => { if (!moved) { haptic(); fold(!folded); } moved = false; });
  /* the card itself can be pulled too: down when it is at its top, up when it is folded; otherwise it scrolls as usual */
  let s = null;
  panel.addEventListener('touchstart', e => {
    s = sheetOn() && e.touches.length === 1 && !e.target.closest('input,select') ? { x: e.touches[0].clientX, y: e.touches[0].clientY, own: null } : null;
    if (!s && pull) pullEnd();
  }, { passive: true });
  panel.addEventListener('touchmove', e => {
    if (!s || s.own === false) return;
    const { clientX: x, clientY: y } = e.touches[0], dx = x - s.x, dy = y - s.y;
    if (s.own === null) {
      if (!dx && !dy) return;
      s.own = Math.abs(dy) > Math.abs(dx) && (folded || (dy > 0 && panel.scrollTop <= 0));
      if (!s.own) return;
      pullStart(y);
    }
    if (e.cancelable) e.preventDefault();
    pullMove(y);
  }, { passive: false });
  const end = () => { if (s && s.own) pullEnd(); s = null; };
  panel.addEventListener('touchend', end); panel.addEventListener('touchcancel', end);
  /* the keyboard reaches a button below the screen: open the sheet */
  panel.addEventListener('focusin', e => { if (folded && !pull && e.target.getBoundingClientRect().bottom > innerHeight) fold(false); });
}

let firstLoad = true, asked = 0, shown = 0, lost = 0;
async function refresh() {
  const n = ++asked, who = role + userId;
  let next;
  try { next = await (await fetch(`/api/state?user_id=${userId}&role=${role}`)).json(); }
  catch (e) { if (++lost >= 3) $('offline').hidden = false; return; }           // say it, instead of showing old data as if it were new
  lost = 0; $('offline').hidden = true;
  if (n < shown || who !== role + userId) return;        // a slow old answer, or one for the screen that was just left
  shown = n;
  try {
    const hadMine = S && S.spots.find(s => s.mine)?.id;
    S = next;
    if (S.users.map(u => u.id + u.name + u.plate).join() !== usersKey && !$('menu').classList.contains('on')) listUsers();
    if (role === 'driver' && !S.users.some(u => u.id === userId)) { userId = S.users[0].id; tabStore.set('cu-user', userId); clean(); firstLoad = true; return refresh(); }      // this driver was removed
    if (chat && chat.at !== undefined && chat.at !== myState()) chat = null;      // an old answer does not stay on a new card
    if (store.get('cu-epoch', '') !== S.epoch) { store.set('cu-epoch', S.epoch); seenReceipt = 0; store.set('cu-receipt', 0); laneSeen = 0; }      // the demo restarted: receipts are new again
    if (firstLoad) {
      firstLoad = false; applyChrome();
      const mine = S.spots.find(s => s.mine);
      requestAnimationFrame(() => { stopAnim(); orient(); cam.w = isPhone() ? WORLD.w : maxW(); cam.cy = ROT ? WORLD.y + WORLD.h / 2 : -1e9; cam.cx = WORLD.x + WORLD.w / 2; clampCam(); applyCam(); if (mine && role === 'driver') focusSpot(mine.id); });
      return;
    }
    render();
    const mine = S.spots.find(s => s.mine)?.id;
    if (role === 'driver' && mine && mine !== hadMine) focusSpot(mine);
  } catch (e) { console.error(e); }
}

/* sheet height feeds the floating controls and the camera limits */
new ResizeObserver(() => { if (sheetOn() ? $('panel').offsetHeight !== sheetH : sheetH) settle(260); }).observe($('panel'));
addEventListener('resize', () => settle(0));

/* menu */
const openMenu = on => {
  $('menu').classList.toggle('on', on); $('scrim').classList.toggle('on', on);
  if (on) { $('menu').removeAttribute('inert'); setTimeout(() => $('menuClose').focus(), 50); } else { $('menu').setAttribute('inert', ''); $('menuBtn').focus(); }
};
$('roleChip').onclick = () => { if (role !== 'driver' || !S) return; haptic(); wallet = !wallet; render(true); if (folded) fold(false); };
$('menuBtn').onclick = () => { haptic(); openMenu(true); };
$('menuClose').onclick = $('scrim').onclick = () => openMenu(false);
addEventListener('keydown', e => { if (e.key === 'Escape' && $('menu').classList.contains('on')) openMenu(false); });
/* what one driver was doing never shows up on another driver's screen */
const clean = () => { wallet = false; sel = eta = pv = best = chat = lowBal = null; takenOpen = askCancel = askReset = false; };
$('roleSeg').onclick = async e => { const b = e.target.closest('button'); if (!b) return; haptic(); role = b.dataset.role; tabStore.set('cu-role', role); clean(); openMenu(false); if (role !== 'driver') await camStatus(); if (role === 'admin') await loadSim(); await refresh(); applyChrome(); };
$('langSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; lang = b.dataset.lang; store.set('cu-lang', lang); applyChrome(); };
$('themeSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; document.documentElement.dataset.theme = b.dataset.theme; store.set('cu-theme', b.dataset.theme); applyChrome(); };
$('user').onchange = e => { userId = +e.target.value; tabStore.set('cu-user', userId); clean(); openMenu(false); firstLoad = true; refresh(); };

/* panel actions */
/* the guard's one question to the server: what about this plate? */
async function checkPlate(plate) {
  if (busy || !plate) return;
  busy = true;
  try {
    const j = await api('/api/gate/check', { plate });
    if (j.ok) { guestOpen = false; sel = null; if ($('g-plate')) $('g-plate').value = ''; if ($('ad-name')) { $('ad-name').value = ''; $('ad-spot').value = ''; } }
  } finally { busy = false; }
  await refresh(); render(true);
  const card = document.querySelector('.gcard'); if (card) { const r = card.getBoundingClientRect(); if (r.top < 60 || r.bottom > innerHeight) card.scrollIntoView({ block: 'center', behavior: reduced ? 'auto' : 'smooth' }); }
}
$('panel').addEventListener('submit', e => { if (e.target.id === 'plateForm') { e.preventDefault(); const v = $('g-plate').value.trim(); if (v) checkPlate(v); else $('g-plate').focus(); } });
$('panel').addEventListener('input', e => { if (e.target.id === 'g-plate') $('typed').innerHTML = typedRows(); if (e.target.id === 'ad-spot') $('adTo').textContent = e.target.value || S.lanes.enter.suggest || ''; });
$('panel').addEventListener('submit', e => { if (e.target.id === 'addForm') { e.preventDefault(); addPerson(); } });
$('panel').addEventListener('submit', e => { if (e.target.id === 'askForm') { e.preventDefault(); ask($('ask').value); } });
async function quotePromise(params) {
  pv = { ...(pv || {}), loading: true, err: null }; render(true);
  pv.low = false;
  const r = await post('/api/promise/quote', { user_id: userId, ...params });
  if (!pv) return;
  pv.loading = false;
  if (r.ok) { pv.q = r.result; pv.err = null; } else { pv.q = null; pv.err = I18N[lang]['e_' + r.error] || t('e_generic'); }
  render(true);
}
async function acceptPromise(ts, mv) {
  const move = mv || (pv && pv.move);
  const j = await api(move ? '/api/promise/move' : '/api/promise', { user_id: userId, t: +ts });
  if (j.ok) { pv = null; chat = null; toast(t('p_given', { t: when(j.result.t), p: pctTxt(j.result.p) })); }
  else if (pv && j.error) { pv.low = j.error === 'low_balance'; pv.err = pv.low ? plain(t('low_need', { n: money(j.need), m: money((S.users.find(u => u.id === userId) || {}).balance) })) : (I18N[lang]['e_' + j.error] || t('e_generic')) + (j.error === 'low_chance' ? ` · ${pctTxt(j.p)}` : ''); render(true); }
  await refresh(); render(true);
}
$('panel').addEventListener('click', async e => {
  const pt = e.target.closest('[data-pt]');
  if (pt) { haptic(); pv.pick = null; quotePromise({ t: +pt.dataset.pt }); return; }
  const b = e.target.closest('button'); if (!b || b.type === 'submit') return;
  if (b.dataset.add) { haptic(); addKind = b.dataset.add; render(true); return; }
  if (b.dataset.pin) { haptic(); pv.pick = 'i' + b.dataset.pin; quotePromise({ in: +b.dataset.pin }); return; }
  if (b.dataset.ptmr) { haptic(); pv.pick = 't' + b.dataset.ptmr; quotePromise({ hhmm: b.dataset.ptmr, day: 1 }); return; }
  if (b.dataset.act === 'promise' || b.dataset.act === 'p-move') { haptic(); pv = { move: b.dataset.act === 'p-move' }; sel = null; best = null; drawRoute(); syncSpots(); render(true); return; }
  if (b.dataset.act === 'w-open') { wallet = true; render(true); return; }
  if (b.dataset.act === 'w-close') { wallet = false; render(true); return; }
  if (b.dataset.act === 'p-close') { pv = null; render(true); drawRoute(); return; }
  if (b.dataset.act === 'p-custom') {
    const v = $('pT') && $('pT').value, tm = $('pTmr') && $('pTmr').checked;
    if (!v) { $('pT') && $('pT').focus(); return; }
    pv.custom = v; pv.tmr = tm; pv.pick = null; quotePromise({ hhmm: v, day: tm ? 1 : 0 }); return;
  }
  if (b.dataset.act === 'p-pick') { haptic(); pv.pick = null; quotePromise({ t: +b.dataset.t }); return; }
  if (b.dataset.act === 'p-accept') { haptic(); await acceptPromise(b.dataset.t, b.dataset.mv); return; }
  const me = S.users.find(u => u.id === userId);
  const a = b.dataset.act;
  if (b.dataset.eta !== undefined) { haptic(); eta = b.dataset.eta ? +b.dataset.eta : null; render(true); return; }
  if (b.dataset.tab) { haptic(); adminTab = b.dataset.tab; tabStore.set('cu-tab', adminTab); askReset = false; if (adminTab === 'ai') await loadSim(); lastKey = ''; applyChrome(); scrollTo(0, 0); return; }
  if (a === 'person') { haptic(); askRemove = askRemove === +b.dataset.id ? null : +b.dataset.id; render(true); return; }
  if (a === 'gone-ask' || a === 'gone-no') { haptic(); askGone = a === 'gone-ask' ? S.lanes.exit.plate : null; render(true); return; }
  if (a === 'cancel-ask' || a === 'cancel-no') { haptic(); askCancel = a === 'cancel-ask'; render(true); return; }
  if (a === 'reset' && !askReset) { haptic(); askReset = true; render(true); setTimeout(() => { askReset = false; render(); }, 4000); return; }
  if (a === 'close') { sel = null; eta = null; lowBal = null; syncSpots(); drawRoute(); render(true); return; }
  if (a === 'best') { getBest(); return; }
  if (b.dataset.zone) { flyZone(b.dataset.zone); return; }
  if (b.dataset.alt) { pickSpot(b.dataset.alt); return; }
  haptic();
  if (a === 'book') { const j = await api('/api/book', { user_id: userId, spot_id: sel, eta }); if (j.ok) { sel = null; eta = null; best = null; lowBal = null; drawRoute(); } else if (j.error === 'low_balance') lowBal = { need: j.need }; }
  else if (a === 'cancel') { askCancel = false; const j = await api('/api/cancel', { user_id: userId }); if (j.ok) toast(t('nlp_cancelled')); }
  else if (a === 'late') { const j = await api('/api/eta', { user_id: userId, minutes: +b.dataset.m }); if (j.ok) toast(t('late_done', { t: hm(j.result.eta) })); else if (String(j.error).startsWith('late_unsafe')) chat = { ok: false, intent: 'late', reply: 'e_' + j.error, confirm: j.alt_t ? 'promise_move' : null, params: j }; }
  else if (a === 'leave') { const j = await api('/api/leave', { user_id: userId, in: +b.dataset.in }); if (j.ok) toast(t('leave_done', { t: hm(j.result.leave_at) })); }
  else if (a === 'nlp-yes') { const j = await api('/api/cancel', { user_id: userId }); chat = j.ok ? { ...chat, confirm: null, reply: 'nlp_cancelled' } : null; }
  else if (a === 'nlp-no') chat = { ...chat, confirm: null, reply: chat.confirm === 'intent' ? 'nlp_unknown' : 'nlp_kept' };
  else if (a === 'nlp-spot') { const j = await api('/api/book', { user_id: userId, spot_id: chat.params.spot, eta: chat.params.eta }); chat = j.ok ? { ok: true, intent: 'book', reply: 'nlp_booked', params: chat.params } : null; }
  else if (a === 'nlp-mean') return ask(chat.text, b.dataset.i);
  else if (a === 'taken' || a === 'taken-x') { takenOpen = a === 'taken'; render(true); if (takenOpen) $('tkPlate').focus(); return; }
  else if (a === 'taken-go') {
    const plate = b.dataset.plate ?? $('tkPlate').value.trim();
    const j = await api('/api/spot/taken', { user_id: userId, plate: plate || null });
    if (j.ok) { takenOpen = false; chat = null; toast(t(j.result.own_spot ? 'taken_done_own' : 'taken_done', { s: j.result.to, m: j.result.metres })); }
  }
  else if (a === 'call' || a === 'call-off') { const j = await api('/api/problem', { user_id: userId, done: a === 'call-off' }); if (j.ok) { if (chat && chat.intent === 'problem') chat = null; if (a === 'call') toast(t('nlp_problem')); } }
  else if (a === 'gone') { askGone = null; const j = await api('/api/guard/gone', { plate: b.dataset.plate }); if (j.ok) { await api('/api/gate/clear', { kind: 'exit' }); toast(t('gone_done', { s: j.result.spot })); } }
  else if (a === 'solved') await api('/api/guard/solved', { id: +b.dataset.id });
  else if (a === 'uninvite') { const j = await api('/api/admin/guest/cancel', { id: +b.dataset.id }); if (j.ok) toast(t('nlp_cancelled')); }
  else if (a === 'car-remove') await api('/api/admin/car/remove', { plate: b.dataset.plate });
  else if (a === 'driver-remove') { const j = await api('/api/admin/driver/remove', { user_id: +b.dataset.id }); if (j.ok) { askRemove = null; toast(t('removed')); } }
  else if (a === 'tariff-by') { const x = S.tariffs.find(r => r.id === +b.dataset.id); const j = await api('/api/admin/tariffs', { tariffs: [{ id: x.id, price: $('tf-' + x.id).value, manual: !x.manual }] }); if (j.ok) { toast(t(x.manual ? 'tariff_to_ai' : 'saved')); await refresh(); $('tf-' + x.id).value = S.tariffs.find(r => r.id === x.id).price; } }
  else if (a === 'saw') { const j = await api('/api/guard/saw', { case: +b.dataset.case, spot_id: b.dataset.spot, empty: !!b.dataset.empty }); if (j.ok && j.result.solved) toast(t('case_done')); }
  else if (a === 'ack') { seenReceipt = +b.dataset.bid; store.set('cu-receipt', seenReceipt); }
  else if (b.dataset.check) { await checkPlate(b.dataset.check); return; }
  else if (['let-out', 'admit', 'confirm', 'lane-x', 'again', 'virtual'].includes(a)) {
    if (busy) return;                                    // a second tap never pays twice
    busy = true; b.disabled = true;
    try {
      if (a === 'let-out') await api('/api/gate/exit', { plate: b.dataset.plate, pay: b.dataset.pay || null, amount: b.dataset.due ? +b.dataset.due : null });
      else if (a === 'admit') { const j = await api('/api/guard/register', { plate: b.dataset.plate, name: $('ad-name').value.trim(), spot_id: $('ad-spot').value || null }); if (j.ok) { guestOpen = false; sel = null; $('ad-name').value = ''; $('ad-spot').value = ''; } }
      else if (a === 'again') { const j = await api('/api/gate/again', { kind: b.dataset.kind }); if (j.ok) toast(t('g_again_sent')); }
      else if (a === 'virtual') await api('/api/gate/virtual', { on: !!b.dataset.on });
      else if (a === 'lane-x') await api('/api/gate/clear', { kind: b.dataset.kind });
      else { const x = [S.lanes.enter, S.lanes.exit].filter(l => l.reason === 'confirm').sort((p, q) => q.n - p.n)[0];
        if (x) await api(x.kind === 'exit' ? '/api/gate/check' : '/api/gate/enter', x.kind === 'exit' ? { plate: x.plate } : { plate: x.plate, confidence: x.confidence, confirmed: true }); }
    } finally { busy = false; b.disabled = false; }
  }
  else if (a === 'camon') { await camOn(); return; }
  else if (a === 'scan-in' || a === 'scan-out') { await scan(a === 'scan-in' ? 'enter' : 'exit'); return; }
  else if (a === 'topup') {
    const j = await api('/api/topup', { user_id: userId, amount: +b.dataset.m || 10 });
    if (j.ok) { wallet = false; toast(j.result.gate && j.result.gate.open ? t('pay_opened') : t('topped', { n: +b.dataset.m || 10 })); if (chat && chat.reply === 'e_low_balance') chat = null; if (pv && pv.low) { pv.low = false; await quotePromise({ t: pv.q.t }); } }
  }
  else if (a === 'cash') await api('/api/cash', { user_id: userId });
  else if (a === 'dyn') { await api('/api/admin/dynamic', { on: !S.dynamic }); }
  else if (a === 'live') { await api('/api/admin/live', { on: !S.live }); }
  else if (a === 'sim-run') { await api('/api/admin/sim'); await loadSim(); }
  else if (a === 'recompute') { const j = await api('/api/admin/recompute'); if (j.ok) toast(t('ev_recompute')); }
  else if (b.dataset.speed) await api('/api/admin/clock', { speed: +b.dataset.speed });
  else if (a === 'jump') await api('/api/admin/clock', { jump: 15 });
  else if (a === 'demo') { const j = await api('/api/admin/demo', { jury: !!b.dataset.jury }); if (j.ok) { seenReceipt = 0; store.set('cu-receipt', 0); sel = null; best = null; chat = null; toast(t(b.dataset.jury ? 'demo_jury_ready' : 'demo_ready')); } }
  else if (a === 'reset') { askReset = false; await api('/api/admin/reset'); seenReceipt = 0; store.set('cu-receipt', 0); sel = null; }
  else if (b.dataset.type) await api('/api/admin/spot', { spot_id: sel, type: b.dataset.type });
  else if (a === 'tariffs') { const j = await api('/api/admin/tariffs', { tariffs: S.tariffs.map(x => ({ id: x.id, price: $('tf-' + x.id).value })) }); if (j.ok) toast(t('saved')); }
  await refresh(); render(true);
  if (b.dataset.type) drawMap();
});

camStatus().then(async () => { if (role === 'admin') await loadSim(); refresh(); setInterval(refresh, 1000);
  setInterval(async () => { if (role === 'admin' && simState.status !== 'done') { await loadSim(); render(); } }, 4000); setInterval(() => { if (role === 'guard' && !(camState.status && camState.status.ready)) camStatus(); }, 4000); });
}
