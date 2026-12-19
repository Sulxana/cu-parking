// CU Parking front end — mobile-first. One page, three views: driver, security, admin.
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
let S = null, sel = null, eta = null, gateResult = null, guestOpen = false, lastMine = null;

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const t = (k, p = {}) => (I18N[lang][k] ?? k).replace(/\{(\w+)\}/g, (_, n) => esc(p[n]));
const money = v => (Math.round((+v || 0) * 100 + 1e-6) / 100).toFixed(2).replace('.', lang === 'ka' ? ',' : '.') + ' ₾';
const pct = v => Math.round(v * 100);
const pad = n => String(n).padStart(2, '0');
const hm = ts => { const d = new Date(ts * 1000); return pad(d.getHours()) + ':' + pad(d.getMinutes()); };
const dur = m => m < 60 ? `${m}<small>${t('min')}</small>` : `${Math.floor(m / 60)}:${pad(m % 60)}<small>${t('h')}</small>`;
const dec = v => String(v).replace('.', lang === 'ka' ? ',' : '.');
const diffBadge = (etaTs, arr) => {
  if (!etaTs) return `<span class="badge">${t('no_eta')}</span>`;
  const d = Math.round((arr - etaTs) / 60);
  return d < -2 ? `<span class="badge ok">${t('early', { m: -d })}</span>` : d > 2 ? `<span class="badge bad">${t('late', { m: d })}</span>` : `<span class="badge">${t('ontime')}</span>`;
};

async function api(path, body) {
  const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
  const j = await r.json();
  if (j.ok === false) toast(I18N[lang]['e_' + j.error] || t('e_generic'));
  return j;
}
let toastTimer;
function toast(msg) { const el = $('toast'); el.textContent = msg; el.classList.add('on'); clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove('on'), 2400); }

/* ---------------- map ---------------- */
const R = (x, y, w, h, f, ex = '') => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${f}" ${ex}/>`;
const LBL = {
  ka: { bld: 'შენობა', annex: 'მიშენება', gate: 'ჭიშკარი', tech: 'ტექ. ნაგებობა', street: 'ახვინძის შესახვევი', n: 'ჩ' },
  en: { bld: 'Building', annex: 'Annex', gate: 'Gate', tech: 'Tech', street: 'Akhvindzis lane', n: 'N' },
};
function baseMap() {
  const L = LBL[lang], F = 'font-family="Inter, Noto Sans Georgian, sans-serif"';
  let h = R(-48, -50, 245, 1010, '#23272c');
  h += R(168, -50, 29, 1010, '#30353b');                                  // street
  h += R(0, 0, 166, 937, '#2c3136');                                       // yard
  h += R(57, 374, 109, 194, '#32373d');                                    // plaza
  h += R(3, 90, 53, 284, '#363c42', 'rx="3"');                             // raised pad
  h += R(-48, -50, 48, 1010, '#3a3530') + R(-48, -50, 214, 50, '#3a3530') + R(-48, 937, 245, 73, '#3a3530'); // building
  h += R(0, 374, 57, 139, '#4a443d', 'rx="4"');                            // annex
  h += R(148, 329, 18, 26, '#4b5158', 'rx="3"') + R(148, 358, 18, 27, '#4b5158', 'rx="3"'); // booths
  h += R(129, 613, 37, 186, '#3f454c', 'rx="4"');                          // tech building
  h += R(147, 802, 19, 135, 'none', 'stroke="#5a6068" stroke-width="2" stroke-dasharray="4 4"'); // cage
  h += `<line x1="147" y1="0" x2="147" y2="328" stroke="#b5413e" stroke-width="3"/>`;
  h += `<line x1="166" y1="470" x2="166" y2="600" stroke="#b5413e" stroke-width="4"/>`;
  h += `<line x1="166" y1="390" x2="166" y2="464" stroke="#ffc700" stroke-width="4" stroke-dasharray="8 6"/>`;
  h += `<g ${F} fill="#8b929a" font-size="12" font-weight="600">`
    + `<text x="-24" y="460" text-anchor="middle" transform="rotate(-90 -24 460)" letter-spacing="2">${L.bld}</text>`
    + `<text x="28" y="444" text-anchor="middle" transform="rotate(-90 28 444)">${L.annex}</text>`
    + `<text x="148" y="706" text-anchor="middle" transform="rotate(-90 148 706)">${L.tech}</text>`
    + `<text x="183" y="200" text-anchor="middle" transform="rotate(-90 183 200)" font-size="11">${L.street}</text>`
    + `<text x="183" y="428" text-anchor="middle" transform="rotate(-90 183 428)" fill="#ffc700" font-weight="700">${L.gate}</text>`
    + `<text x="183" y="-22" text-anchor="middle" fill="#c9ced4" font-weight="700">↑ ${L.n}</text></g>`;
  return `<g>${h}</g><g id="spots"></g>`;
}
function drawSpots() {
  const g = $('spots'); if (!g || !S) return;
  g.innerHTML = S.spots.map(s => {
    const pts = s.pts.map(p => p.join(',')).join(' ');
    const cx = s.pts.reduce((a, p) => a + p[0], 0) / s.pts.length, cy = s.pts.reduce((a, p) => a + p[1], 0) / s.pts.length;
    let fill = 'rgba(255,255,255,.035)', stroke = 'rgba(255,255,255,.5)', ink = '#e9ecef', sw = 1.5;
    if (s.type === 'disabled' && s.status === 'free') { fill = 'rgba(47,107,255,.22)'; stroke = '#7aa0ff'; }
    if (s.type === 'vip' && s.status === 'free') stroke = '#ffc700';
    if (s.status === 'hold') { fill = '#ffc700'; ink = '#111'; stroke = '#ffc700'; }
    if (s.status === 'parked') { fill = '#59616b'; stroke = '#59616b'; ink = '#e9ecef'; }
    if (s.mine) { fill = '#2f6bff'; stroke = '#9ab8ff'; ink = '#fff'; sw = 3; }
    if (s.id === sel) { stroke = '#ffffff'; sw = 4; if (s.status === 'free') fill = 'rgba(47,107,255,.35)'; }
    const tag = s.type === 'vip' ? 'VIP' : s.type === 'disabled' ? '♿' : s.type === 'staff' ? 'STAFF' : '';
    return `<g class="spot" data-id="${s.id}" tabindex="0" role="button" aria-label="${s.id} ${t(s.mine ? 'mine' : s.status)}">`
      + `<polygon points="${pts}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" stroke-linejoin="round"/>`
      + `<text x="${cx}" y="${cy + (tag ? -1 : 4)}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${ink}" font-family="Inter, sans-serif" pointer-events="none">${s.id}</text>`
      + (tag ? `<text x="${cx}" y="${cy + 11}" text-anchor="middle" font-size="8.5" font-weight="700" fill="${ink}" opacity=".85" font-family="Inter, sans-serif" pointer-events="none">${tag}</text>` : '')
      + `</g>`;
  }).join('');
}

/* ---------------- driver ---------------- */
function progress(m) {
  const step = Math.min(3, Math.floor(m / 15));
  return `<div class="prog">${[1, 1.5, 2, 3].map((k, i) => `<div class="${i === step ? 'on' : ''}"><p><i style="width:${Math.max(0, Math.min(1, (m - i * 15) / 15)) * 100}%"></i></p><span>×${dec(k)}</span></div>`).join('')}</div>`;
}
function driverView() {
  const my = S.my, me = S.users.find(u => u.id === userId) || S.users[0];
  if (my && ['done', 'cancelled', 'expired'].includes(my.status) && my.id > seenReceipt) {
    const sub = my.status === 'cancelled' ? t('end_cancelled') : my.status === 'expired' ? t('end_expired') : my.spot_id;
    return `<div class="card"><p class="eyebrow">${t('receipt')} · ${esc(sub)}</p>
      <div class="sum"><span>${t('hold_part')}</span><b class="num">${money(my.hold_cost)}</b></div>
      ${my.status === 'done' ? `<div class="sum"><span>${t('park_part')}</span><b class="num">${money(my.park_cost)}</b></div>` : ''}
      <div class="sum tot"><span>${t('total')}</span><span class="num">${money((my.hold_cost || 0) + (my.park_cost || 0))}</span></div>
      <p class="mut" style="margin-bottom:12px">${t('paid_sim')}</p>
      <button type="button" class="btn pri full" data-act="ack" data-bid="${my.id}">${t('ok')}</button></div>`;
  }
  if (my && my.status === 'hold') {
    const exp = hm(my.created_at + 3600);
    return `<div class="card"><p class="eyebrow">${t('holding')} · ${esc(my.spot_id)}</p>
      <div class="between"><p class="hero">${dur(my.live_minutes)}</p><p class="hero">${money(my.live_cost)}</p></div>
      ${progress(my.live_minutes)}
      <p class="mut" style="margin:6px 0 14px">${t('expires', { t: exp })}${my.eta_at ? ' · ' + t('eta_at', { t: hm(my.eta_at) }) : ''}</p>
      <div class="stack"><button type="button" class="btn acc full" data-act="gate">${t('at_gate')} <span class="tag">${t('demo')}</span></button>
      <button type="button" class="btn text" data-act="cancel">${t('cancel')}</button></div></div>`;
  }
  if (my && my.status === 'parked') {
    return `<div class="card"><p class="eyebrow">${t('parked_title')} · ${esc(my.spot_id)}</p>
      <div class="between"><p class="hero">${dur(my.live_minutes)}</p><p class="hero">${money(my.live_cost + (my.hold_cost || 0))}</p></div>
      <p class="mut" style="margin:4px 0 14px">${t('now_rate', { p: money(my.price_now) })}</p>
      <button type="button" class="btn pri full" data-act="leave">${t('leave')} <span class="tag">${t('demo')}</span></button></div>`;
  }
  if (sel) {
    const s = S.spots.find(x => x.id === sel);
    const typeLine = s.type !== 'regular' ? `<p class="mut">${t('type_' + s.type)}</p>` : '';
    const head = `<div class="between"><div><p class="eyebrow">${t('spot')}</p><p class="title">${s.id}</p></div><button type="button" class="ib" data-act="close" aria-label="×">✕</button></div>${typeLine}`;
    if (s.status !== 'free') return `<div class="card">${head}<p class="mut" style="margin-top:8px">${t(s.status === 'parked' ? 'taken' : 'held')}</p></div>`;
    const ok = s.type === 'regular' || (s.type === 'vip' && ['vip', 'guest'].includes(me.role)) || (s.type === 'staff' && me.role === 'staff') || (s.type === 'disabled' && me.disabled);
    if (!ok) return `<div class="card">${head}<p class="mut" style="margin-top:8px">${t('not_for_you')}</p></div>`;
    const opts = [10, 20, 30, 45, null].map(m => `<button type="button" class="opt ${eta === m ? 'on' : ''}" data-eta="${m ?? ''}">${m ?? t('none')}</button>`).join('');
    return `<div class="card">${head}
      <p class="h3" style="margin-top:14px">${t('arrive_in')} <span class="mut" style="font-weight:500">(${t('min')})</span></p><div class="opts">${opts}</div>
      <button type="button" class="btn pri full" style="margin-top:14px" data-act="book">${t('book_btn')} · ${money(S.hold_rate)}${t('per_h')}</button>
      <p class="mut" style="margin-top:8px;text-align:center">${t('price_line', { rate: money(S.hold_rate) })}</p></div>`;
  }
  return `<div class="card"><p class="title">${t('pick_title')}</p><p class="mut" style="margin:4px 0 12px">${t('pick_sub')}</p>
    <div class="chips"><span class="chip"><b>${t('free_n', { n: S.counts.free })}</b></span><span class="chip">${t('park_rate', { p: money(S.park_price) })}</span><span class="chip">${t('hold_rate', { p: money(S.hold_rate) })}</span></div>
    <div class="chips" style="margin-top:10px"><span class="chip"><i class="dot d-free"></i>${t('free')}</span><span class="chip"><i class="dot d-hold"></i>${t('hold')}</span><span class="chip"><i class="dot d-park"></i>${t('parked')}</span><span class="chip"><i class="dot d-mine"></i>${t('mine')}</span></div></div>`;
}

/* ---------------- security ---------------- */
function feed(n = 12) {
  return `<ul class="feed">${S.events.slice(0, n).map(e => `<li><b>${hm(e.ts)}</b> · ${t('ev_' + e.kind, { ...e, total: money(e.total), cost: money(e.cost) })}</li>`).join('')}</ul>`;
}
function guardView() {
  const r = gateResult;
  let banner = '';
  if (r && r.kind === 'enter') banner = r.open ? `<div class="banner ok">✓ ${t('r_open', { spot: r.spot })}</div>` : `<div class="banner bad">✕ ${t(r.reason === 'already_inside' ? 'r_already' : 'r_nobook', { spot: r.spot })}</div>`;
  if (r && r.kind === 'exit') banner = r.open ? `<div class="banner ok">✓ ${t('r_exit', { total: money(r.total) })}</div>` : `<div class="banner bad">✕ ${t('r_notin')}</div>`;
  const free = S.spots.filter(s => s.status === 'free' && (s.type === 'regular' || s.type === 'vip'));
  const inside = S.parked_list.map(p => `<div class="li"><div><span class="plate">${esc(p.plate)}</span><small>${esc(p.spot_id)} · ${hm(p.arrived_at)}${p.created_by === 'guard' ? ' · ' + t('guest') : ''}</small></div><button type="button" class="btn ghost" style="min-height:44px" data-exit="${esc(p.plate)}">${t('exit')}</button></div>`).join('');
  return `<div class="card stack"><p class="h3">${t('gate')}</p>
      <input id="g-plate" class="plate-in" autocomplete="off" autocapitalize="characters" placeholder="AA-001-AA" aria-label="${t('plate')}">
      <div class="row" style="display:grid;grid-template-columns:1fr 1fr"><button type="button" class="btn pri" data-act="enter">${t('enter')}</button><button type="button" class="btn ghost" data-act="exit">${t('exit')}</button></div>${banner}</div>
    <details id="guest" ${guestOpen ? 'open' : ''}><summary>${t('add_guest')}</summary><div class="stack">
      <label class="field" for="r-plate">${t('plate')}<input id="r-plate" autocomplete="off" autocapitalize="characters"></label>
      <label class="field" for="r-name">${t('guest_name')}<input id="r-name" autocomplete="off"></label>
      <label class="field" for="r-spot">${t('spot')}<select id="r-spot"><option value="">${t('auto_spot')}</option>${free.map(s => `<option value="${s.id}">${s.id}${s.type === 'vip' ? ' · VIP' : ''}</option>`).join('')}</select></label>
      <button type="button" class="btn acc full" data-act="register">${t('register')}</button></div></details>
    <div class="card"><div class="between"><p class="h3" style="margin:0">${t('inside')}</p><span class="badge">${S.parked_list.length}</span></div><div class="list">${inside}</div></div>
    <details><summary>${t('journal')}</summary><div>${feed()}</div></details>`;
}

/* ---------------- admin ---------------- */
function adminView() {
  const s = sel && S.spots.find(x => x.id === sel);
  const arr = S.arrivals.map(a => `<div class="li"><div><span class="plate">${esc(a.plate)}</span><small>${esc(a.spot_id)} · ${hm(a.arrived_at)}</small></div>${a.created_by === 'guard' ? `<span class="badge">${t('guest')}</span>` : diffBadge(a.eta_at, a.arrived_at)}</div>`).join('');
  return `<div class="kpis">
      <div class="kpi hl"><span>${t('k_load')}</span><b>${pct(S.load)}%</b></div>
      <div class="kpi"><span>${t('k_hold')}</span><b>${S.counts.hold}</b></div>
      <div class="kpi"><span>${t('k_parked')}</span><b>${S.counts.parked}</b></div>
      <div class="kpi"><span>${t('k_rev')}</span><b>${money(S.revenue)}</b></div></div>
    <div class="card stack"><p class="h3" style="margin:0">${t('demo_time')}</p>
      <div class="seg3">${[1, 10, 60].map(v => `<button type="button" class="${S.speed === v ? 'on' : ''}" data-speed="${v}">×${v}</button>`).join('')}</div>
      <div class="row" style="display:grid;grid-template-columns:1fr 1fr"><button type="button" class="btn" data-act="jump">+15 ${t('min')}</button><button type="button" class="btn ghost" data-act="reset">${t('restart')}</button></div></div>
    <div class="card"><p class="h3">${t('spot_type')}${s ? ' · ' + s.id : ''}</p>${s ? `<div class="opts four">${['regular', 'vip', 'staff', 'disabled'].map(v => `<button type="button" class="opt ${s.type === v ? 'on' : ''}" data-type="${v}">${t('t_' + v)}</button>`).join('')}</div>` : `<p class="mut">${t('tap_spot')}</p>`}</div>
    <div class="card"><p class="h3">${t('arrivals')}</p><div class="list">${arr}</div></div>
    <details><summary>${t('tariffs')}</summary><div><div class="tariffs">${S.tariffs.map(x => `<label class="field" for="tf-${x.id}">${pad(x.start_h)}–${pad(x.end_h)}<input id="tf-${x.id}" type="number" inputmode="decimal" step="0.1" min="0" value="${x.price}"></label>`).join('')}</div><button type="button" class="btn pri full" data-act="tariffs">${t('save')}</button></div></details>
    <details><summary>${t('journal')}</summary><div>${feed(20)}</div></details>`;
}

/* ---------------- render ---------------- */
let lastHtml = '';
function render() {
  if (!S) return;
  $('clock').innerHTML = `${hm(S.now)}${S.speed !== 1 ? `<small>×${S.speed}</small>` : ''}`;
  drawSpots();
  const html = role === 'driver' ? `<div class="sheet">${driverView()}</div>` : role === 'guard' ? guardView() : adminView();
  if (html === lastHtml) return;
  const keep = {}, act = document.activeElement?.id;
  document.querySelectorAll('#panel input, #panel select').forEach(e => { if (e.id) keep[e.id] = e.value; });
  $('panel').innerHTML = html; lastHtml = html;
  for (const [id, v] of Object.entries(keep)) { const e = $(id); if (e) e.value = v; }
  if (act && $(act)) $(act).focus();
  const g = $('guest'); if (g) g.addEventListener('toggle', () => { guestOpen = g.open; });
  // keep the driver's own spot in view
  const mine = S.spots.find(x => x.mine);
  if (role === 'driver' && mine && mine.id !== lastMine && innerWidth < 900) {
    document.querySelector(`.spot[data-id="${mine.id}"]`)?.scrollIntoView({ block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  }
  lastMine = mine ? mine.id : null;
}
function applyChrome() {
  document.documentElement.lang = lang;
  $('app').className = 'app ' + role;
  document.querySelectorAll('[data-i18n]').forEach(e => e.textContent = t(e.dataset.i18n));
  $('roleChip').textContent = t('role_' + role);
  $('menuBtn').setAttribute('aria-label', t('settings'));
  for (const b of document.querySelectorAll('#roleSeg button')) b.classList.toggle('on', b.dataset.role === role);
  for (const b of document.querySelectorAll('#langSeg button')) b.classList.toggle('on', b.dataset.lang === lang);
  for (const b of document.querySelectorAll('#themeSeg button')) b.classList.toggle('on', b.dataset.theme === document.documentElement.dataset.theme);
  $('userRow').hidden = role !== 'driver';
  if (S) $('user').innerHTML = S.users.map(u => `<option value="${u.id}" ${u.id === userId ? 'selected' : ''}>${esc(u.name)} · ${esc(u.plate)}</option>`).join('');
  $('map').innerHTML = baseMap();
  lastHtml = '';
  render();
}
async function refresh() {
  try {
    const first = !S;
    S = await (await fetch('/api/state?user_id=' + userId)).json();
    if (first) applyChrome(); else render();
  } catch (e) {}
}

/* sheet height → map padding, so every spot can scroll above the sheet */
new ResizeObserver(() => document.documentElement.style.setProperty('--sheet-h', $('panel').offsetHeight + 12 + 'px')).observe($('panel'));

/* ---------------- events ---------------- */
const openMenu = on => { $('menu').hidden = !on; $('scrim').hidden = !on; if (on) $('menuClose').focus(); };
$('menuBtn').onclick = () => openMenu(true);
$('menuClose').onclick = $('scrim').onclick = () => openMenu(false);
addEventListener('keydown', e => { if (e.key === 'Escape') openMenu(false); });
$('roleSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; role = b.dataset.role; store.set('cu-role', role); sel = null; gateResult = null; applyChrome(); };
$('langSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; lang = b.dataset.lang; store.set('cu-lang', lang); applyChrome(); };
$('themeSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; document.documentElement.dataset.theme = b.dataset.theme; store.set('cu-theme', b.dataset.theme); applyChrome(); };
$('user').onchange = e => { userId = +e.target.value; store.set('cu-user', userId); sel = null; refresh(); };

const pick = el => { const g = el.closest('.spot'); if (!g) return; sel = sel === g.dataset.id ? null : g.dataset.id; eta = null; lastHtml = ''; render(); };
$('map').addEventListener('click', e => pick(e.target));
$('map').addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(e.target); } });

$('panel').addEventListener('click', async e => {
  const b = e.target.closest('button'); if (!b) return;
  const me = S.users.find(u => u.id === userId);
  const a = b.dataset.act;
  if (b.dataset.eta !== undefined) { eta = b.dataset.eta ? +b.dataset.eta : null; lastHtml = ''; render(); return; }
  if (a === 'close') { sel = null; lastHtml = ''; render(); return; }
  if (a === 'book') { const j = await api('/api/book', { user_id: userId, spot_id: sel, eta }); if (j.ok) { sel = null; eta = null; } }
  else if (a === 'cancel') await api('/api/cancel', { user_id: userId });
  else if (a === 'gate') await api('/api/gate/enter', { plate: me.plate });
  else if (a === 'leave') await api('/api/gate/exit', { plate: me.plate });
  else if (a === 'ack') { seenReceipt = +b.dataset.bid; store.set('cu-receipt', seenReceipt); }
  else if (a === 'enter' || a === 'exit') {
    const plate = $('g-plate').value.trim(); if (!plate) { $('g-plate').focus(); return; }
    const j = await api(a === 'enter' ? '/api/gate/enter' : '/api/gate/exit', { plate });
    if (j.ok) {
      gateResult = { kind: a, ...j.result };
      if (a === 'enter' && !j.result.open && j.result.reason === 'no_booking') { guestOpen = true; lastHtml = ''; render(); $('r-plate').value = plate; $('r-name').focus(); return; }
    }
  }
  else if (b.dataset.exit) { const j = await api('/api/gate/exit', { plate: b.dataset.exit }); if (j.ok) gateResult = { kind: 'exit', ...j.result }; }
  else if (a === 'register') {
    const plate = $('r-plate').value.trim(); if (!plate) { $('r-plate').focus(); return; }
    const j = await api('/api/guard/register', { plate, name: $('r-name').value.trim(), spot_id: $('r-spot').value || null });
    if (j.ok) { gateResult = { kind: 'enter', ...j.result }; guestOpen = false; $('r-plate').value = ''; $('r-name').value = ''; }
  }
  else if (b.dataset.speed) await api('/api/admin/clock', { speed: +b.dataset.speed });
  else if (a === 'jump') await api('/api/admin/clock', { jump: 15 });
  else if (a === 'reset') { await api('/api/admin/reset'); seenReceipt = 0; store.set('cu-receipt', 0); sel = null; }
  else if (b.dataset.type) await api('/api/admin/spot', { spot_id: sel, type: b.dataset.type });
  else if (a === 'tariffs') { const j = await api('/api/admin/tariffs', { tariffs: S.tariffs.map(x => ({ id: x.id, price: $('tf-' + x.id).value })) }); if (j.ok) toast(t('saved')); }
  lastHtml = '';
  refresh();
});

refresh();
setInterval(refresh, 1000);
}
