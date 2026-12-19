// CU Parking front end: one page, three roles (driver, security, admin).
{
const $ = id => document.getElementById(id);
const store = {
  get(k, d) { try { return localStorage.getItem(k) ?? d } catch (e) { return d } },
  set(k, v) { try { localStorage.setItem(k, v) } catch (e) {} },
};
let lang = store.get('cu-lang', 'ka');
let role = store.get('cu-role', 'driver');
let userId = +store.get('cu-user', '1');
let sel = null;            // selected spot id
let S = null;              // last server state
let gateResult = null;     // last gate answer shown to security
let seenReceipt = +store.get('cu-receipt', '0');

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const t = (k, p = {}) => (I18N[lang][k] ?? k).replace(/\{(\w+)\}/g, (_, n) => esc(p[n]));
const fm = v => (Math.round((+v || 0) * 100 + 1e-6) / 100).toFixed(2).replace('.', lang === 'ka' ? ',' : '.') + ' ₾';
const pct = v => Math.round(v * 100);
const hm = ts => { const d = new Date(ts * 1000); return String(d.getHours()).padStart(2, '0') + ':' + String(d.getMinutes()).padStart(2, '0'); };
const dec = v => String(v).replace('.', lang === 'ka' ? ',' : '.');
const diffText = (eta, arr) => {
  if (!eta) return `<span class="mut">${t('no_eta')}</span>`;
  const d = Math.round((arr - eta) / 60);
  return d < -2 ? `<span class="early">${t('early', { m: -d })}</span>` : d > 2 ? `<span class="late">${t('late', { m: d })}</span>` : t('ontime');
};

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json();
  if (j.ok === false) toast(t('e_' + j.error) !== 'e_' + j.error ? t('e_' + j.error) : t('e_generic'));
  return j;
}
let toastTimer;
function toast(msg) { const el = $('toast'); el.textContent = msg; el.classList.add('on'); clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove('on'), 2600); }

/* ---------- map ---------- */
const R = (x, y, w, h, f, ex = '') => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${f}" ${ex}/>`;
const T = (x, y, s, ex = '') => `<text x="${x}" y="${y}" ${ex}>${s}</text>`;
const BASE_LABELS = {
  ka: { uni: 'კავკასიის უნივერსიტეტი', north: 'ჩრდილოეთის ფრთა', annex: 'მიშენება', lane: 'მოძრაობის ზოლი', plaza: 'მოედანი', gate: 'ჭიშკარი', tech: 'ტექ. ნაგებობა', cage: 'გალია', street: 'ახვინძის შესახვევი' },
  en: { uni: 'Caucasus University', north: 'North wing', annex: 'Annex', lane: 'Driving lane', plaza: 'Plaza', gate: 'Gate', tech: 'Tech building', cage: 'Cage', street: 'Akhvindzis lane' },
};
function baseMap() {
  const L = BASE_LABELS[lang];
  let h = R(-135, -70, 400, 1080, '#2b3035') + R(185, -70, 80, 1080, '#454b52');
  h += `<line x1="225" y1="-70" x2="225" y2="1010" stroke="#d9dcdf" stroke-width="2" stroke-dasharray="18 14"/>`;
  h += R(147, -70, 38, 400, '#2f3a33') + R(0, 0, 165, 937, '#3c4147') + R(147, 0, 18, 330, '#2f3a33');
  h += R(57, 374, 108, 194, '#474d54') + R(3, 90, 53, 284, '#5a6067', 'stroke="#7d848c" stroke-width="1.5"');
  h += R(-135, -70, 135, 1080, '#c2654b') + R(-135, -70, 282, 70, '#c2654b') + R(-135, 937, 320, 73, '#c2654b');
  h += R(0, 374, 57, 139, '#d9c7a8') + R(22, 354, 36, 20, '#a9a08f') + R(22, 513, 36, 8, '#a9a08f');
  h += R(148, 329, 19, 26, '#8a9097') + R(148, 358, 19, 27, '#8a9097');
  h += R(129, 613, 46, 186, '#6b7179');
  for (let i = 0; i < 4; i++) h += R(138, 630 + i * 42, 28, 26, '#d9dcdf', 'rx="2"');
  h += R(147, 802, 33, 135, 'none', 'stroke="#a9aeb4" stroke-width="2" stroke-dasharray="4 4"');
  h += `<line x1="147" y1="0" x2="147" y2="330" stroke="#c0393b" stroke-width="5"/>`;
  h += `<line x1="165" y1="470" x2="165" y2="600" stroke="#c0393b" stroke-width="6"/>`;
  h += `<line x1="168" y1="392" x2="168" y2="462" stroke="#f2f3f4" stroke-width="5" stroke-dasharray="9 9"/>`;
  for (const [x, y, r] of [[205, 40, 40], [200, 150, 45], [210, 260, 38]]) h += `<circle cx="${x}" cy="${y}" r="${r}" fill="#2f6b3f" opacity=".55"/>`;
  h += `<g font-family="Noto Sans Georgian, sans-serif" fill="#f2f3f4" font-size="13">`
    + T(-68, 250, L.uni, 'text-anchor="middle" transform="rotate(-90 -68 250)" font-size="20" font-weight="700" fill="#2b1a14"')
    + T(5, -30, L.north, 'font-size="14" fill="#2b1a14"')
    + T(28, 440, L.annex, 'text-anchor="middle" transform="rotate(-90 28 440)" font-size="12" fill="#2b1a14" font-weight="700"')
    + T(84, 250, L.lane, 'text-anchor="middle" transform="rotate(-90 84 250)" fill="#d9dcdf"')
    + T(84, 720, L.lane, 'text-anchor="middle" transform="rotate(-90 84 720)" fill="#d9dcdf"')
    + T(100, 470, L.plaza, 'text-anchor="middle"')
    + T(178, 428, L.gate, 'text-anchor="middle" transform="rotate(-90 178 428)" fill="#ffcc00"')
    + T(156, 706, L.tech, 'text-anchor="middle" transform="rotate(-90 156 706)" font-size="12" fill="#15171a"')
    + T(166, 870, L.cage, 'text-anchor="middle" transform="rotate(-90 166 870)" font-size="12"')
    + T(240, 180, L.street, 'text-anchor="middle" transform="rotate(-90 240 180)" font-size="15" fill="#e9ebed"')
    + `</g><g transform="translate(245,-30)" fill="#f2f3f4"><path d="M0 -30L10 0L0 -7L-10 0Z"/><text y="18" text-anchor="middle" font-size="14" font-family="Noto Sans Georgian, sans-serif">${lang === 'ka' ? 'ჩ' : 'N'}</text></g>`;
  return `<g id="base">${h}</g><g id="spots"></g>`;
}
function spotsLayer() {
  const g = $('spots'); if (!g || !S) return;
  g.innerHTML = S.spots.map(s => {
    const pts = s.pts.map(p => p.join(',')).join(' ');
    const cx = s.pts.reduce((a, p) => a + p[0], 0) / s.pts.length, cy = s.pts.reduce((a, p) => a + p[1], 0) / s.pts.length;
    const fill = s.status === 'hold' ? 'rgba(255,204,0,.9)' : s.status === 'parked' ? 'rgba(255,92,77,.88)' : s.type === 'disabled' ? 'rgba(31,95,191,.75)' : s.type === 'staff' ? 'rgba(160,166,173,.35)' : 'rgba(0,0,0,.001)';
    const stroke = s.id === sel ? '#8fb4ff' : s.mine ? '#ffffff' : '#ffcc00';
    const sw = s.id === sel || s.mine ? 4 : 2;
    const ink = s.status === 'free' ? '#f2f3f4' : '#15171a';
    const tag = s.type === 'vip' ? 'VIP' : s.type === 'disabled' ? (lang === 'ka' ? 'შშმ' : '♿') : s.type === 'staff' ? (lang === 'ka' ? 'პერს' : 'STF') : '';
    return `<g class="spot" data-id="${s.id}" tabindex="0" role="button" aria-label="${s.id}, ${t(s.status)}${tag ? ', ' + tag : ''}">`
      + `<polygon points="${pts}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" stroke-linejoin="round"/>`
      + `<text x="${cx}" y="${cy + (tag ? 0 : 4)}" text-anchor="middle" font-size="11" fill="${ink}" font-family="Noto Sans Georgian, sans-serif" pointer-events="none">${s.id}</text>`
      + (tag ? `<text x="${cx}" y="${cy + 12}" text-anchor="middle" font-size="9" fill="${ink}" font-family="Noto Sans Georgian, sans-serif" pointer-events="none">${tag}</text>` : '')
      + `</g>`;
  }).join('');
}

/* ---------- side panels ---------- */
function statsCard() {
  return `<div class="card"><div class="kpi">
    <div><span>${t('load')}</span><b>${pct(S.load)}%</b></div>
    <div><span>${t('park_now')}</span><b>${fm(S.park_price)}</b></div>
    <div><span>${t('hold_now')}</span><b>${fm(S.hold_rate)}</b></div>
    <div><span>${t('free')}</span><b>${S.counts.free}</b></div></div></div>`;
}
function segBar(minutes) {
  const step = Math.min(3, Math.floor(minutes / 15));
  return `<div class="seg">${[1, 1.5, 2, 3].map((m, i) => `<div class="${i === step ? 'on' : ''}"><p><i style="width:${Math.max(0, Math.min(1, (minutes - i * 15) / 15)) * 100}%"></i></p><span>×${dec(m)}</span></div>`).join('')}</div>`;
}
function driverPanel() {
  const users = S.users.map(u => `<option value="${u.id}" ${u.id === userId ? 'selected' : ''}>${esc(u.name)} · ${esc(u.plate)}</option>`).join('');
  let h = `<div class="card"><label for="user">${t('driver')}<select id="user">${users}</select></label></div>`;
  const my = S.my, me = S.users.find(u => u.id === userId);
  if (my && my.status === 'hold') {
    h += `<div class="card"><h2>${t('my_hold', { id: my.spot_id })}</h2><p class="big">${my.live_minutes} ${lang === 'ka' ? 'წთ' : 'min'} · ${fm(my.live_cost)}</p>
      ${segBar(my.live_minutes)}
      <p class="mut">${t('hold_rate_line', { rate: fm(my.base_rate), mult: dec(my.mult) })} ${my.eta_at ? t('eta_was', { t: hm(my.eta_at) }) : t('eta_none')}</p>
      <div class="row"><button type="button" class="b pri" id="b-gate">${t('at_gate')}</button><button type="button" class="b dan" id="b-cancel">${t('cancel')}</button></div>
      <p class="sim">${t('sim_gate')}</p></div>`;
  } else if (my && my.status === 'parked') {
    h += `<div class="card"><h2>${t('my_parked', { id: my.spot_id })}</h2><p class="big">${my.live_minutes} ${lang === 'ka' ? 'წთ' : 'min'} · ${fm(my.live_cost + (my.hold_cost || 0))}</p>
      <p class="mut">${t('parked_line', { price: fm(my.price_now) })}</p>
      <div class="row"><button type="button" class="b pri" id="b-leave">${t('leave')}</button></div><p class="sim">${t('sim_gate')}</p></div>`;
  } else if (my && ['done', 'cancelled', 'expired'].includes(my.status) && my.id > seenReceipt) {
    const note = my.status === 'cancelled' ? t('ended_cancelled') : my.status === 'expired' ? t('ended_expired') : '';
    h += `<div class="card"><h2>${t('receipt')} · ${esc(my.spot_id)}</h2>
      <div class="rc"><span>${t('hold_part')}</span><b>${fm(my.hold_cost)}</b></div>
      ${my.status === 'done' ? `<div class="rc"><span>${t('park_part')}</span><b>${fm(my.park_cost)}</b></div>` : ''}
      <div class="rc tot"><span>${t('total')}</span><b>${fm((my.hold_cost || 0) + (my.park_cost || 0))}</b></div>
      <p class="mut">${note} ${t('pay_sim')}</p><button type="button" class="b pri" id="b-new" data-bid="${my.id}">${t('new_booking')}</button></div>`;
  } else if (sel) {
    const s = S.spots.find(x => x.id === sel);
    if (s.status === 'parked') h += `<div class="card"><h2>${t('spot_busy_t', { id: s.id })}</h2></div>`;
    else if (s.status === 'hold') h += `<div class="card"><h2>${t('spot_held_t', { id: s.id })}</h2></div>`;
    else {
      const allowed = s.type === 'regular' || (s.type === 'vip' && ['vip', 'guest'].includes(me.role)) || (s.type === 'staff' && me.role === 'staff') || (s.type === 'disabled' && me.disabled);
      h += `<div class="card"><h2>${t('spot_free', { id: s.id })}</h2>${s.type !== 'regular' ? `<p class="mut">${t('type_' + s.type)}</p>` : ''}`;
      if (!allowed) h += `<p>${t('not_for_you')}</p>`;
      else h += `<p class="mut">${t('hold_explain', { rate: fm(S.hold_rate), price: fm(S.park_price), pct: pct(S.hold_pct), load: pct(S.load) })}</p>
        <h3>${t('when_arrive')}</h3><div class="row">${[10, 20, 30, 45].map(m => `<button type="button" class="b pri" data-eta="${m}">${t('min_in', { m })}</button>`).join('')}<button type="button" class="b" data-eta="0">${t('no_time')}</button></div>`;
      h += `</div>`;
    }
  } else h += `<div class="card"><h2>${t('choose_spot')}</h2><p class="mut">${t('choose_spot_p')}</p></div>`;
  return h + statsCard();
}
function journal() {
  return `<div class="card"><h3>${t('journal')}</h3><ul class="feed">${S.events.slice(0, 12).map(e => {
    const p = { ...e, cost: fm(e.cost), total: fm(e.total) };
    return `<li><b>${hm(e.ts)}</b> · ${t('ev_' + e.kind, p)}</li>`;
  }).join('')}</ul></div>`;
}
function guardPanel() {
  const r = gateResult;
  const res = !r ? '' : r.kind === 'enter'
    ? (r.open ? `<div class="res ok">${t('r_open', { spot: r.spot })}</div>` : r.reason === 'already_inside' ? `<div class="res no">${t('r_already', { spot: r.spot })}</div>` : `<div class="res no">${t('r_nobook')}</div>`)
    : (r.open ? `<div class="res ok">${t('r_exit', { spot: r.spot, min: r.minutes, total: fm(r.total) })}</div>` : `<div class="res no">${t('r_notin')}</div>`);
  const free = S.spots.filter(s => s.status === 'free' && (s.type === 'regular' || s.type === 'vip'));
  const inside = S.parked_list.map(p => `<tr><td>${esc(p.plate)}</td><td>${esc(p.spot_id)}</td><td>${hm(p.arrived_at)}</td><td>${p.created_by === 'guard' ? esc(p.guest_name || t('guest')) : ''}</td><td><button type="button" class="b" data-exit="${esc(p.plate)}">${t('exit')}</button></td></tr>`).join('');
  return `<div class="card"><h2>${t('gate')}</h2><p class="mut">${t('gate_p')}</p>
      <div class="form"><label for="g-plate">${t('plate')}<input id="g-plate" autocomplete="off" placeholder="AA-001-AA"></label></div>
      <div class="row"><button type="button" class="b pri" id="g-enter">${t('enter')}</button><button type="button" class="b" id="g-exit">${t('exit')}</button></div>${res}</div>
    <div class="card"><h2>${t('guest_reg')}</h2><p class="mut">${t('guest_p')}</p>
      <div class="form"><label for="r-plate">${t('plate')}<input id="r-plate" autocomplete="off"></label>
      <label for="r-name">${t('guest_name')}<input id="r-name" autocomplete="off"></label>
      <label for="r-spot">${t('spot_opt')}<select id="r-spot"><option value="">—</option>${free.map(s => `<option value="${s.id}" ${s.id === sel ? 'selected' : ''}>${s.id}${s.type === 'vip' ? ' · VIP' : ''}</option>`).join('')}</select></label></div>
      <button type="button" class="b pri" id="r-go">${t('register')}</button></div>
    <div class="card"><h3>${t('inside')} (${S.parked_list.length})</h3><div class="scroll"><table><thead><tr><th>${t('plate')}</th><th>${t('spot')}</th><th>${t('since')}</th><th>${t('guest')}</th><th></th></tr></thead><tbody>${inside}</tbody></table></div></div>`
    + journal();
}
function adminPanel() {
  const arr = S.arrivals.map(a => `<tr><td>${esc(a.plate)}</td><td>${esc(a.spot_id)}</td><td>${a.eta_at ? hm(a.eta_at) : '—'}</td><td>${hm(a.arrived_at)}</td><td>${a.created_by === 'guard' ? t('guest') : diffText(a.eta_at, a.arrived_at)}</td></tr>`).join('');
  const s = sel && S.spots.find(x => x.id === sel);
  return `<div class="card"><div class="kpi">
      <div class="hl"><span>${t('kpi_load')}</span><b>${pct(S.load)}%</b></div>
      <div><span>${t('kpi_hold')}</span><b>${S.counts.hold}</b></div>
      <div><span>${t('kpi_parked')}</span><b>${S.counts.parked}</b></div>
      <div><span>${t('kpi_rev')}</span><b>${fm(S.revenue)}</b></div></div></div>
    <div class="card"><h3>${t('demo_time')}</h3><p class="mut">${t('demo_time_p')}</p><div class="row">
      ${[1, 10, 60].map(v => `<button type="button" class="b ${S.speed === v ? 'pri' : ''}" data-speed="${v}">×${v}</button>`).join('')}
      <button type="button" class="b" id="a-jump">${t('jump15')}</button><button type="button" class="b dan" id="a-reset">${t('reset')}</button></div></div>
    <div class="card"><h3>${t('spot_types')}</h3>${s ? `<div class="row"><b>${s.id}</b><select id="a-type">${['regular', 'vip', 'staff', 'disabled'].map(v => `<option value="${v}" ${s.type === v ? 'selected' : ''}>${t('t_' + v)}</option>`).join('')}</select></div>` : `<p class="mut">${t('spot_types_p')}</p>`}</div>
    <div class="card"><h3>${t('arrivals')}</h3><div class="scroll"><table><thead><tr><th>${t('plate')}</th><th>${t('spot')}</th><th>${t('promised')}</th><th>${t('arrived')}</th><th>${t('diff')}</th></tr></thead><tbody>${arr}</tbody></table></div></div>
    <div class="card"><h3>${t('tariffs')}</h3><div class="form">${S.tariffs.map(x => `<label for="tf-${x.id}">${pad(x.start_h)}:00–${pad(x.end_h)}:00<input id="tf-${x.id}" type="number" step="0.1" min="0" value="${x.price}"></label>`).join('')}</div><button type="button" class="b pri" id="a-tariffs">${t('save')}</button></div>`
    + journal();
}
const pad = n => String(n).padStart(2, '0');

function render() {
  if (!S) return;
  $('clock').innerHTML = `${hm(S.now)}<small>${t('speed')} ×${S.speed}</small>`;
  spotsLayer();
  // keep what the person is typing across refreshes
  const keep = {}, act = document.activeElement?.id;
  document.querySelectorAll('#side input, #side select').forEach(e => { if (e.id) keep[e.id] = e.value; });
  $('side').innerHTML = role === 'driver' ? driverPanel() : role === 'guard' ? guardPanel() : adminPanel();
  for (const [id, v] of Object.entries(keep)) { const e = $(id); if (e && id !== 'user' && id !== 'a-type' && !(id === 'r-spot' && sel)) e.value = v; }
  if (act && $(act)) $(act).focus();
}
function applyI18n() {
  document.documentElement.lang = lang;
  document.querySelectorAll('[data-i18n]').forEach(e => e.textContent = t(e.dataset.i18n));
  $('lang').textContent = lang === 'ka' ? 'EN' : 'KA';
  $('theme').textContent = document.documentElement.dataset.theme === 'dark' ? '☀' : '☾';
  document.querySelectorAll('#roles button').forEach(b => b.classList.toggle('on', b.dataset.role === role));
  $('map').innerHTML = baseMap();
  render();
}

async function refresh() {
  try { S = await (await fetch('/api/state?user_id=' + userId)).json(); render(); } catch (e) {}
}

/* ---------- events ---------- */
$('roles').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; role = b.dataset.role; store.set('cu-role', role); sel = null; gateResult = null; applyI18n(); });
$('lang').onclick = () => { lang = lang === 'ka' ? 'en' : 'ka'; store.set('cu-lang', lang); applyI18n(); };
$('theme').onclick = () => { const d = document.documentElement; d.dataset.theme = d.dataset.theme === 'dark' ? 'light' : 'dark'; store.set('cu-theme', d.dataset.theme); applyI18n(); };
const pickSpot = el => { const g = el.closest('.spot'); if (!g) return; sel = sel === g.dataset.id ? null : g.dataset.id; render(); };
$('map').addEventListener('click', e => pickSpot(e.target));
$('map').addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pickSpot(e.target); } });
$('side').addEventListener('change', async e => {
  if (e.target.id === 'user') { userId = +e.target.value; store.set('cu-user', userId); sel = null; refresh(); }
  if (e.target.id === 'a-type') { await api('/api/admin/spot', { spot_id: sel, type: e.target.value }); refresh(); }
});
$('side').addEventListener('click', async e => {
  const b = e.target.closest('button'); if (!b) return;
  const me = S.users.find(u => u.id === userId);
  if (b.dataset.eta !== undefined) { const j = await api('/api/book', { user_id: userId, spot_id: sel, eta: +b.dataset.eta || null }); if (j.ok) sel = null; }
  else if (b.id === 'b-cancel') await api('/api/cancel', { user_id: userId });
  else if (b.id === 'b-gate') await api('/api/gate/enter', { plate: me.plate });
  else if (b.id === 'b-leave') await api('/api/gate/exit', { plate: me.plate });
  else if (b.id === 'b-new') { seenReceipt = +b.dataset.bid; store.set('cu-receipt', seenReceipt); }
  else if (b.id === 'g-enter' || b.id === 'g-exit') {
    const plate = $('g-plate').value.trim(); if (!plate) return;
    const j = await api(b.id === 'g-enter' ? '/api/gate/enter' : '/api/gate/exit', { plate });
    if (j.ok) { gateResult = { kind: b.id === 'g-enter' ? 'enter' : 'exit', ...j.result }; if (!j.result.open && j.result.reason === 'no_booking') setTimeout(() => { const r = $('r-plate'); if (r) r.value = plate; }, 0); }
  }
  else if (b.dataset.exit) { const j = await api('/api/gate/exit', { plate: b.dataset.exit }); if (j.ok) gateResult = { kind: 'exit', ...j.result }; }
  else if (b.id === 'r-go') {
    const plate = $('r-plate').value.trim(); if (!plate) return;
    const j = await api('/api/guard/register', { plate, name: $('r-name').value.trim(), spot_id: $('r-spot').value || null });
    if (j.ok) { gateResult = { kind: 'enter', ...j.result }; $('r-plate').value = ''; $('r-name').value = ''; sel = null; }
  }
  else if (b.dataset.speed) await api('/api/admin/clock', { speed: +b.dataset.speed });
  else if (b.id === 'a-jump') await api('/api/admin/clock', { jump: 15 });
  else if (b.id === 'a-reset') { await api('/api/admin/reset', {}); seenReceipt = 0; store.set('cu-receipt', 0); sel = null; }
  else if (b.id === 'a-tariffs') { await api('/api/admin/tariffs', { tariffs: S.tariffs.map(x => ({ id: x.id, price: $('tf-' + x.id).value })) }); toast(t('saved')); }
  refresh();
});

applyI18n();
refresh();
setInterval(refresh, 1000);
}
