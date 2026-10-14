/* mini-kp shell. Loaded in <head> by every page (it applies the saved theme before the first paint) and exposes
   window.KP:
     api(path, opts)            JSON fetch with the session cookie (+ X-API-Key when one is stored in sessionStorage
                                "kp-key"); throws an Error with .status and .message read from {"detail": ...}
     requireUser()              GET /auth/me; redirects to /login?next=... on 401; resolves with the user
     mountShell({active, ws})   top bar: app name, navigation, workspace switcher, theme, user menu;
                                resolves {user, config, workspaces, ws, workspace, appName}
     wsFromUrl() esc() fmtDate() fmtDur() toast() confirmDialog() poll() watchRun() runHtml() badge() key() setKey()
   The theme is the same localStorage "kp-theme" + data-theme scheme as chat.html, so the preference is shared. */
(function () {
  'use strict';
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const local = {
    get(k) { try { return localStorage.getItem(k) || ''; } catch { return ''; } },
    set(k, v) { try { if (v) localStorage.setItem(k, v); else localStorage.removeItem(k); } catch { /* storage unavailable */ } },
  };
  const session = {
    get(k) { try { return sessionStorage.getItem(k) || ''; } catch { return ''; } },
    set(k, v) { try { if (v) sessionStorage.setItem(k, v); else sessionStorage.removeItem(k); } catch { /* storage unavailable */ } },
  };
  const KP = { user: null };

  // ---- theme: light by default, dark only when the person picks it ----------------------------------
  const THEMES = ['light', 'dark'];
  const themeName = () => (local.get('kp-theme') === 'dark' ? 'dark' : 'light');
  const SUN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M4.6 4.6l1.4 1.4M18 18l1.4 1.4M2.5 12h2M19.5 12h2M4.6 19.4L6 18M18 6l1.4-1.4"/></svg>';
  const MOON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/></svg>';
  function applyTheme(name) {
    document.documentElement.setAttribute('data-theme', name === 'dark' ? 'dark' : 'light');
    const b = document.getElementById('kp-theme');
    if (b) {
      const dark = name === 'dark';
      if (b.classList.contains('kp-icon')) b.innerHTML = dark ? SUN : MOON; else b.textContent = dark ? 'Light theme' : 'Dark theme';
      b.title = dark ? 'Switch to the light theme' : 'Switch to the dark theme'; b.setAttribute('aria-label', b.title);
    }
  }
  // the brand mark: three kinds of things (a table, a column, a meaning) joined, in their own colours
  const MARK = '<svg viewBox="0 0 26 26" aria-hidden="true"><path d="M7 8.5L18.5 6M7 8.5l5 11M18.5 6l-6.5 13.5" stroke="var(--line-strong)" stroke-width="1.6" fill="none" stroke-linecap="round"/>'
    + '<rect x="2.5" y="4" width="9" height="9" rx="2.5" fill="var(--c-asset)"/><circle cx="19" cy="6" r="3.6" fill="var(--c-field)"/><path d="M12.5 15.2l3.6 2.1v4.2l-3.6 2.1-3.6-2.1v-4.2z" fill="var(--c-concept)"/></svg>';
  function cycleTheme() { const next = THEMES[(THEMES.indexOf(themeName()) + 1) % THEMES.length]; local.set('kp-theme', next); applyTheme(next); }
  applyTheme(themeName());

  // ---- HTTP ---------------------------------------------------------------------------------------
  const key = () => session.get('kp-key').trim();
  function headers(extra) {
    const h = { Accept: 'application/json', ...(extra || {}) };
    const k = key(); if (k && !h['X-API-Key']) h['X-API-Key'] = k;
    return h;
  }
  function detailText(data, res) {
    const d = data && typeof data === 'object' && !Array.isArray(data) && 'detail' in data ? data.detail : data;
    if (typeof d === 'string' && d.trim()) return d;
    if (Array.isArray(d) && d.length) {
      return d.map(x => x && x.msg ? ((x.loc || []).filter(p => p !== 'body' && typeof p === 'string').join('.') + ': ' + x.msg).replace(/^: /, '') : JSON.stringify(x)).join('; ');
    }
    if (d && typeof d === 'object' && typeof d.message === 'string') return d.message;
    const known = { 401: 'Sign in to continue', 403: 'You are not allowed to do this', 404: 'Not found', 409: 'Already exists or busy', 429: 'Too many attempts, try again in a minute' };
    return known[res.status] || `${res.status} ${res.statusText || 'error'}`;
  }
  async function api(path, opts = {}) {
    const o = { credentials: 'same-origin', ...opts, headers: headers(opts.headers) };
    if (o.body !== undefined && o.body !== null && typeof o.body !== 'string' && !(o.body instanceof FormData)) o.body = JSON.stringify(o.body);
    if (typeof o.body === 'string' && !o.headers['Content-Type']) o.headers['Content-Type'] = 'application/json';
    let res;
    try { res = await fetch(path, o); } catch (err) { const e = new Error('Could not reach the server. Check your connection and try again.'); e.status = 0; e.network = true; throw e; }
    const text = await res.text();
    let data = null; if (text) { try { data = JSON.parse(text); } catch { data = text; } }
    if (!res.ok) {
      if (res.status === 401 && KP.user && !opts.noRedirect) toLogin();
      const e = new Error(detailText(data, res)); e.status = res.status; e.data = data; throw e;
    }
    return data;
  }
  function toLogin() { location.replace('/login?next=' + encodeURIComponent(location.pathname + location.search)); }
  let userPromise = null;
  function requireUser() {
    if (!userPromise) {
      userPromise = api('/auth/me', { noRedirect: true }).then(u => { KP.user = u; return u; }).catch(e => {
        if (e.status === 401) { toLogin(); return new Promise(() => {}); }
        toast(e.message, 'error'); throw e;
      });
    }
    return userPromise;
  }

  // ---- workspace from the URL ----------------------------------------------------------------------
  function wsFromUrl() {
    const q = new URLSearchParams(location.search).get('ws'); if (q && q.trim()) return q.trim();
    const m = location.pathname.match(/^\/workspaces\/([^/]+)/); return m ? decodeURIComponent(m[1]) : '';
  }
  function goWs(id) {
    local.set('kp-ws', id);
    const m = location.pathname.match(/^\/workspaces\/[^/]+(.*)$/);
    if (m) { location.href = '/workspaces/' + encodeURIComponent(id) + m[1]; return; }
    const u = new URL(location.href); u.searchParams.set('ws', id); location.href = u.toString();
  }

  // ---- the top bar ---------------------------------------------------------------------------------
  async function mountShell(opts = {}) {
    let workspacesError = null;
    const [user, config, wsList] = await Promise.all([
      requireUser(),
      api('/auth/config').catch(() => ({})),
      api('/v1/workspaces').catch(e => { workspacesError = e; toast('Could not load workspaces: ' + e.message, 'error'); return []; }),
    ]);
    const workspaces = Array.isArray(wsList) ? wsList : [];
    let ws = opts.ws || wsFromUrl();
    if (!ws) { const r = local.get('kp-ws'); ws = workspaces.some(w => w.id === r) ? r : (workspaces[0] ? workspaces[0].id : ''); }
    if (ws) local.set('kp-ws', ws);
    const workspace = workspaces.find(w => w.id === ws) || null;
    const appName = (config && config.app_name) || 'Knowledge Platform';
    const t = document.title.split(' · ')[0]; document.title = t && t !== appName ? t + ' · ' + appName : appName;
    const e = encodeURIComponent, w = ws ? e(ws) : '';
    // Home lists the workspaces; every other link acts on the workspace chosen in the pill beside the brand
    const links = [
      ['home', 'Home', '/'],
      ['overview', 'Overview', ws && `/workspaces/${w}`], ['chat', 'Ask', ws && `/chat?ws=${w}`],
      ['data', 'Data', ws && `/workspaces/${w}/data`], ['knowledge', 'Knowledge', ws && `/workspaces/${w}/knowledge`],
      ['graph', 'Graph', ws && `/graph?ws=${w}`], ['review', 'Review', ws && `/review?ws=${w}`],
    ].filter(l => l[2]);
    const active = opts.active === 'workspaces' ? 'home' : opts.active;
    const name = user.name || user.email || user.id || 'You';
    const initials = String(name).split(/[\s@._-]+/).filter(Boolean).slice(0, 2).map(p => p[0].toUpperCase()).join('') || '?';
    const header = document.createElement('header');
    header.className = 'kp-top';
    header.innerHTML = `<a class="kp-brand" href="/">${MARK}<span>${esc(appName)}</span></a>
      ${workspaces.length ? `<span class="kp-scope"><select id="kp-ws" aria-label="Workspace" title="Switch workspace">${!ws ? '<option value="">Choose a workspace</option>' : ''}${workspaces.map(x => `<option value="${esc(x.id)}"${x.id === ws ? ' selected' : ''}>${esc(x.name || x.id)}</option>`).join('')}</select></span>` : ''}
      <nav class="kp-nav" aria-label="Main">${links.map(l => `<a href="${esc(l[2])}"${l[0] === active ? ' aria-current="page"' : ''}>${esc(l[1])}</a>`).join('')}</nav>
      <div class="kp-right">
        <button class="kp-icon" id="kp-theme" type="button"></button>
        <details class="kp-user">
          <summary aria-label="Account menu"><span class="av" aria-hidden="true">${esc(initials)}</span><span class="nm">${esc(name)}</span></summary>
          <div class="kp-menu">
            <div class="who"><b>${esc(name)}</b><span>${esc(user.email || '')}</span><span>${esc(user.role || '')}${user.kind === 'api_key' ? ' (API key)' : ''}</span></div>
            <a href="/settings">Settings</a>
            <button type="button" id="kp-logout">Sign out</button>
          </div>
        </details>
      </div>`;
    document.body.prepend(header);
    applyTheme(themeName());
    header.querySelector('#kp-theme').addEventListener('click', cycleTheme);
    const sel = header.querySelector('#kp-ws'); if (sel) sel.addEventListener('change', () => { if (sel.value) goWs(sel.value); });
    header.querySelector('#kp-logout').addEventListener('click', async () => {
      try { await api('/auth/logout', { method: 'POST', noRedirect: true }); } catch { /* the cookie is gone either way */ }
      session.set('kp-key', ''); location.href = '/login';
    });
    const det = header.querySelector('.kp-user');
    document.addEventListener('click', ev => { if (det.open && !det.contains(ev.target)) det.open = false; });
    document.addEventListener('keydown', ev => { if (ev.key === 'Escape' && det.open) { det.open = false; det.querySelector('summary').focus(); } });
    return { user, config: config || {}, workspaces, workspacesError, ws, workspace, appName };
  }

  // ---- small helpers -------------------------------------------------------------------------------
  function fmtDate(v) {
    if (!v) return '—';
    const d = new Date(v); if (Number.isNaN(d.getTime())) return String(v);
    const now = new Date(), time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    if (d.toDateString() === now.toDateString()) return 'today ' + time;
    const opts = { month: 'short', day: 'numeric' }; if (d.getFullYear() !== now.getFullYear()) opts.year = 'numeric';
    return d.toLocaleDateString([], opts) + ' ' + time;
  }
  function fmtDur(sec) {
    if (sec === null || sec === undefined || sec === '') return '';
    const s = Number(sec); if (Number.isNaN(s)) return String(sec);
    if (s < 1) return (s * 1000).toFixed(0) + ' ms';
    if (s < 60) return s.toFixed(s < 10 ? 1 : 0) + ' s';
    return Math.floor(s / 60) + ' min ' + Math.round(s % 60) + ' s';
  }
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  async function poll(fn, intervalMs, until) {
    for (;;) { const v = await fn(); if (until(v)) return v; await sleep(intervalMs); }
  }
  // follow a pipeline/knowledge run until it is done or failed; onUpdate gets every snapshot
  async function watchRun(ws, runId, onUpdate, intervalMs = 2000) {
    let misses = 0;
    return poll(async () => {
      let run;
      try { run = await api(`/v1/workspaces/${encodeURIComponent(ws)}/runs/${encodeURIComponent(runId)}`); misses = 0; }
      catch (e) { if (e.status && e.status !== 0 && e.status < 500) throw e; if (++misses >= 4) throw e; return { status: 'running', id: runId, stages: [], message: 'Waiting for the server…', _miss: true }; }
      if (onUpdate) onUpdate(run);
      return run;
    }, intervalMs, r => r.status === 'done' || r.status === 'failed');
  }
  function badge(status, label) {
    const s = String(status || '').toLowerCase();
    return `<span class="badge ${esc(s)}">${esc(label || s || 'unknown')}</span>`;
  }
  function detailsText(d) {
    if (d === null || d === undefined || d === '') return '';
    if (typeof d !== 'object') return String(d);
    if (Array.isArray(d)) return d.map(detailsText).join(', ');
    return Object.entries(d).map(([k, v]) => `${k} ${typeof v === 'object' && v !== null ? JSON.stringify(v) : v}`).join(' · ');
  }
  function runHtml(run) {
    if (!run) return '';
    const st = run.status || 'queued';
    const stages = (run.stages || []).map(s => `<li><span class="mono">${esc(s.stage || s.name || '')}</span>${s.seconds !== undefined && s.seconds !== null ? `<span class="sec">${esc(fmtDur(s.seconds))}</span>` : ''}${s.details ? `<span class="det">${esc(detailsText(s.details))}</span>` : ''}</li>`).join('');
    return `<div class="run ${esc(st)}"><div class="rh">${badge(st)}<span class="mono">${esc(run.kind || 'run')}</span><span>started ${esc(fmtDate(run.started_at))}${run.finished_at ? ' · finished ' + esc(fmtDate(run.finished_at)) : ''}</span>${run.id ? `<span class="mono" title="run id">${esc(run.id)}</span>` : ''}</div>
      ${stages ? `<ol class="stages">${stages}</ol>` : (st === 'queued' || st === 'running' ? '<p class="help"><span class="spin"></span>Waiting for the first stage…</p>' : '')}
      ${run.message ? `<p class="${st === 'failed' ? 'err' : 'help'}">${esc(run.message)}</p>` : ''}
      ${run.result && typeof run.result === 'object' && Object.keys(run.result).length ? `<details><summary class="help">Result</summary><pre class="code">${esc(JSON.stringify(run.result, null, 1))}</pre></details>` : ''}</div>`;
  }
  function toast(message, kind = 'info') {
    let box = document.getElementById('kp-toasts');
    if (!box) { box = document.createElement('div'); box.id = 'kp-toasts'; box.className = 'kp-toasts'; box.setAttribute('role', 'status'); box.setAttribute('aria-live', 'polite'); document.body.appendChild(box); }
    const t = document.createElement('div'); t.className = 'kp-toast ' + (kind || 'info'); t.textContent = message; box.appendChild(t);
    setTimeout(() => { t.classList.add('out'); setTimeout(() => t.remove(), 300); }, kind === 'error' ? 7000 : 3500);
    return t;
  }
  // an in-page confirm (never window.confirm: it blocks browser automation); resolves true/false
  function confirmDialog(message, opts = {}) {
    return new Promise(resolve => {
      const prev = document.activeElement;
      const ov = document.createElement('div'); ov.className = 'kp-overlay';
      ov.innerHTML = `<div class="kp-dialog" role="dialog" aria-modal="true" aria-labelledby="kp-dlg-msg"><p id="kp-dlg-msg">${esc(message)}</p>
        <div class="acts"><button type="button" class="btn" data-x="0">${esc(opts.cancelLabel || 'Cancel')}</button><button type="button" class="btn ${opts.danger ? 'danger' : 'primary'}" data-x="1">${esc(opts.okLabel || 'Confirm')}</button></div></div>`;
      const buttons = () => [...ov.querySelectorAll('button')];
      const done = v => { document.removeEventListener('keydown', onKey); ov.remove(); if (prev && prev.focus) prev.focus(); resolve(v); };
      const onKey = ev => {
        if (ev.key === 'Escape') { ev.preventDefault(); done(false); }
        if (ev.key === 'Tab') { const b = buttons(), i = b.indexOf(document.activeElement); ev.preventDefault(); b[(i + (ev.shiftKey ? -1 : 1) + b.length) % b.length].focus(); }
      };
      ov.addEventListener('click', ev => { const b = ev.target.closest('button[data-x]'); if (b) done(b.dataset.x === '1'); else if (ev.target === ov) done(false); });
      document.addEventListener('keydown', onKey);
      document.body.appendChild(ov); ov.querySelector('button[data-x="0"]').focus();
    });
  }
  // run an async action from a button: disables it while it runs, restores it, and (unless quiet) reports the
  // error as a toast; the error is rethrown either way so the caller can also show it inline
  async function busy(btn, fn, quiet) {
    const was = btn ? btn.textContent : '';
    if (btn) { btn.setAttribute('aria-busy', 'true'); btn.disabled = true; }
    try { return await fn(); }
    catch (e) { if (!quiet) toast(e.message || String(e), 'error'); throw e; }
    finally { if (btn) { btn.removeAttribute('aria-busy'); btn.disabled = false; btn.textContent = was; } }
  }

  Object.assign(KP, { api, requireUser, mountShell, wsFromUrl, goWs, esc, fmtDate, fmtDur, toast, confirmDialog, poll, watchRun, runHtml, badge, detailsText, busy,
    headers, key, setKey: v => session.set('kp-key', (v || '').trim()), theme: { name: themeName, apply: applyTheme, cycle: cycleTheme },
    local, session, sleep });
  window.KP = KP;
})();
