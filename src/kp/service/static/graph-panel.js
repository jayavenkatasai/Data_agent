/* "What the agent looked at": a live subgraph of the workspace knowledge graph that grows while an analyst
   answer streams in. Draws ONLY the nodes the events mention (plus the asset of a column hit and the concept a
   column maps to, exactly as the events give them) and the edges among them that either exist in the cached
   workspace graph or are given by the events. Node/edge styling mirrors graph.html's platform style and reads
   the same CSS colour tokens, so the panel follows the page's light/dark theme.

   Usage (see chat.html):
     const panel = KPGraphPanel.create({ net, trail, onCounts, onTrail });
     panel.load(ws, key);          // fetch + cache the workspace graph once per workspace (+ optional API key)
     panel.reset();                // new question: clear graph, trail and queue
     panel.push(event);            // one streamed event; drawn from a queue at a human pace
     panel.rebuild(answer, trail); // restore from a stored answer.trace, no animation
     panel.restyle(); panel.resize(); panel.focus(urns); panel.getTrail()
   Needs vis-network (window.vis) loaded first; degrades to a text-only trail without it. */
(function () {
  'use strict';
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
  const push = (m, k, v) => { const a = m.get(k); if (a) a.push(v); else m.set(k, [v]); };
  const MAX_NODES = 60;                 // keeps the layout readable and the physics smooth
  const HOLDERS_PER_CONCEPT = 3;        // search hits are evidence, not the answer: show a few per concept
  // ms between queued events; "normal" is deliberately unhurried so the reasoning can be read as it lands
  const PACES = { slow: [650, 950], normal: [380, 560], fast: [140, 220] };
  const SETTLE_MS = 700;                // physics off this long after the last node was added
  const EDGE_LABELS = new Set(['HAS_FIELD', 'MAPPED_TO', 'PROPOSED', 'REFERENCES', 'DERIVED_FROM', 'RELATED_TO', 'DEFINES', 'HAS_ATTRIBUTE']);
  const SHAPE = { Source: 'diamond', Asset: 'box', Field: 'dot', Concept: 'hexagon', Term: 'triangle' };
  // role precedence: a node only ever moves up (hit -> selected -> used), never back down
  const RANK = { tables: 1, columns: 1, holder: 1, values: 2, concepts: 2, concept: 2, term: 2, bridge: 3, lineage: 3, join: 4, selected: 5, used: 6, metric: 7 };
  const FAINT = new Set(['tables', 'columns', 'holder', 'values', 'concepts', 'concept', 'term']);
  const ROLE_WORDS = { tables: 'table the search found', columns: 'column the search found', holder: 'holds a matched concept',
    values: 'holds a value the question quotes', concepts: 'business concept the question is about', concept: 'business concept the question is about',
    term: 'glossary term', bridge: 'bridge table (added only to join)', lineage: 'where the used column comes from', join: 'join key',
    selected: 'table chosen for the query', used: 'column used in the query', metric: 'metric from the semantic layer' };
  const EDGE_WORDS = { HAS_FIELD: 'has column', REFERENCES: 'join key', DERIVED_FROM: 'derived from', MAPPED_TO: 'means',
    PROPOSED: 'proposed meaning (in review)', HAS_ATTRIBUTE: 'has attribute', RELATED_TO: 'related to', DEFINES: 'defines' };

  // ---- theme tokens & colour maths -----------------------------------------------------------
  function T() {
    const cs = getComputedStyle(document.documentElement); const g = k => cs.getPropertyValue(k).trim();
    return { ink: g('--ink'), muted: g('--muted'), card: g('--card'), paper: g('--paper'), line: g('--line'), bar: g('--bar'), focus: g('--focus'),
      Asset: g('--c-asset') || '#2a78d6', Concept: g('--c-concept') || '#eb6834', Field: g('--c-field') || '#1baf7a',
      Term: g('--c-term') || '#eda100', Source: g('--c-source') || '#e87ba4', lineage: g('--c-lineage') || '#6250d6',
      Metric: g('--c-metric') || g('--c-concept') || '#a04fc0' };
  }
  function rgb(c) {
    const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(String(c).trim()); if (!m) return null;
    let h = m[1]; if (h.length === 3) h = h.split('').map(x => x + x).join('');
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }
  function mix(a, b, t) {
    const A = rgb(a), B = rgb(b); if (!A || !B) return a;
    return '#' + A.map((v, i) => Math.round(v + (B[i] - v) * t).toString(16).padStart(2, '0')).join('');
  }
  function rgba(c, alpha) { const v = rgb(c); return v ? `rgba(${v[0]}, ${v[1]}, ${v[2]}, ${alpha})` : c; }
  const ease = x => 1 - Math.pow(1 - x, 3);

  // ---- workspace graph cache ----------------------------------------------------------------
  const cache = new Map();
  function indexGraph(data) {
    const G = { workspace: data.workspace, nodes: new Map(), out: new Map(), in: new Map(), parentOf: new Map(), byConcept: new Map(),
      termByName: new Map(), edges: new Map() };
    for (const n of data.nodes || []) {
      G.nodes.set(n.id, n);
      if (n.label === 'Concept' && n.props && n.props.concept_id) G.byConcept.set(n.props.concept_id, n.id);
      if (n.label === 'Term' && n.props && n.props.name) G.termByName.set(String(n.props.name).toLowerCase(), n.id);
    }
    for (const e of data.edges || []) {
      push(G.out, e.s, e); push(G.in, e.t, e); G.edges.set(`${e.s}|${e.l}|${e.t}`, e);
      if (e.l === 'HAS_FIELD') G.parentOf.set(e.t, e.s);
    }
    return G;
  }
  // the session cookie authenticates; X-API-Key is sent only when a key was stored on the settings page
  function loadGraph(ws, key) {
    const id = `${ws}|${key || ''}`;
    if (!cache.has(id)) {
      const headers = { Accept: 'application/json' }; if (key) headers['X-API-Key'] = key;
      const p = fetch(`/v1/workspaces/${encodeURIComponent(ws)}/graph`, { headers, credentials: 'same-origin' })
        .then(r => { if (!r.ok) throw new Error(`${r.status}`); return r.json(); })
        .then(indexGraph)
        .catch(() => { cache.delete(id); return null; });
      cache.set(id, p);
    }
    return cache.get(id);
  }
  // a node the events mention but the cached graph does not have (graph not loaded, or a newer pipeline run)
  function syntheticNode(urn) {
    const tail = urn.split(':').pop() || urn;
    const label = /:pack\./.test(urn) ? 'Concept' : tail.includes('.') ? 'Field' : 'Asset';
    return { id: urn, label, props: { name: tail.split('.').pop(), concept_id: label === 'Concept' ? tail : undefined, synthetic: true } };
  }

  // ---- the panel ---------------------------------------------------------------------------
  function create(opts) {
    const els = { net: opts.net, trail: opts.trail };
    const onCounts = opts.onCounts || (() => {}), onTrail = opts.onTrail || (() => {}), onIdle = opts.onIdle || (() => {});
    let G = null, graphPromise = Promise.resolve(null);
    let network = null, nodesDS = null, edgesDS = null;
    const drawn = new Map();      // urn -> { role, n }
    const edgeRole = new Map();   // edge id -> 'join' | 'lineage' | null
    const tweens = new Map();     // urn -> { t0, from, to }
    const selectedTables = [];    // urns, in order chosen (for trail focus of plan/step lines)
    let queue = [], running = false, gen = 0, currentStep = null, settleTimer = null, fitAt = 0, raf = 0;
    let trail = [];
    let tip = null;
    let pace = PACES[opts.speed] || PACES.normal;
    // once the viewer pans, zooms or drags, the panel stops re-fitting the view and keeps physics off while the
    // pointer is down: the graph must never fight the hand that touches it
    let userMoved = false, userHeld = false;
    const paceScale = () => Math.max(1, pace[0] / 200);

    // ---- names, kinds, tooltips (same vocabulary as graph.html) ----------------------------
    const nodeOf = urn => (G && G.nodes.get(urn)) || syntheticNode(urn);
    function shortName(n) { const p = n.props || {}; if (n.label === 'Concept' && p.concept_kind === 'attribute' && p.concept_id) return p.concept_id.split('.')[1]; return p.name || n.id; }
    function fullName(n) {
      const p = n.props || {};
      if (n.label === 'Field') { const a = G && G.nodes.get(G.parentOf.get(n.id)); return (a ? a.props.name + '.' : '') + (p.name || ''); }
      if (n.label === 'Concept') return p.concept_id || p.name || n.id;
      return p.name || n.id;
    }
    function kindWord(n) {
      const p = n.props || {};
      if (n.label === 'Asset') return p.asset_type || 'table';
      if (n.label === 'Field') return p.kind === 'chunk' ? 'text chunk' : (p.data_type || 'column').toLowerCase();
      if (n.label === 'Concept') return (p.concept_kind || 'concept') + (p.is_key ? ' · key' : '');
      if (n.label === 'Source') return (p.source_type || '') + ' source';
      return 'glossary term';
    }
    function meaningOf(id) {
      if (!G) return null; let best = null, prop = null;
      for (const e of G.out.get(id) || []) {
        if (e.l === 'MAPPED_TO' && (!best || (e.p.confidence || 0) > (best.p.confidence || 0))) best = e;
        if (e.l === 'PROPOSED' && !prop) prop = e;
      }
      if (best && G.nodes.get(best.t)) return { text: G.nodes.get(best.t).props.concept_id, status: best.p.status === 'approved' ? 'approved' : 'accepted' };
      if (prop && G.nodes.get(prop.t)) return { text: G.nodes.get(prop.t).props.concept_id, status: 'awaiting review' };
      return null;
    }
    function tipHtml(urn) {
      const d = drawn.get(urn); const n = d ? d.n : nodeOf(urn); const p = n.props || {};
      let h = `<b class="mono">${esc(fullName(n))}</b><br><span class="desc">${esc(n.label)} · ${esc(kindWord(n))}</span>`;
      if (p.business_name && p.business_name !== p.name) h += `<br>${esc(p.business_name)}`;
      if (n.label === 'Concept' && p.description) h += `<br>${esc(p.description)}`;
      const m = (n.label === 'Asset' || n.label === 'Field') ? meaningOf(urn) : null;
      if (m) h += `<br><span class="desc">means</span> ${esc(m.text)}${m.status !== 'accepted' ? ` <span class="desc">· ${esc(m.status)}</span>` : ''}`;
      if (n.label === 'Term' && p.definition) h += `<br>${esc(p.definition)}`;
      if (d) h += `<br><span class="desc">why:</span> ${esc(ROLE_WORDS[d.role] || d.role)}`;
      return h;
    }
    function tipEl(urn) { const div = document.createElement('div'); div.innerHTML = tipHtml(urn); return div; }

    // ---- styling: graph.html's platform style plus a role overlay --------------------------
    function baseNode(n, t) {
      const col = t[n.label] || t.muted, p = n.props || {};
      const o = { id: n.id, label: shortName(n), shape: SHAPE[n.label] || 'dot', borderWidth: 2, borderWidthSelected: 3, opacity: 1,
        color: { background: col, border: col, highlight: { background: col, border: t.ink }, hover: { background: col, border: t.ink } },
        font: { color: t.ink, face: 'Instrument Sans', size: 13, bold: { color: t.ink } }, shadow: { enabled: false, color: 'rgba(0,0,0,0)', size: 0, x: 0, y: 0 },
        shapeProperties: { borderDashes: false, borderRadius: 4 }, size: 10, margin: { top: 5, bottom: 5, left: 8, right: 8 } };
      if (n.label === 'Asset') {
        o.color.background = t.card; o.color.highlight.background = t.focus; o.color.hover.background = t.focus;
        o.margin = { top: 7, bottom: 7, left: 10, right: 10 }; o.font.face = 'JetBrains Mono'; o.font.size = 13;
        if (p.asset_type === 'view') o.shapeProperties.borderDashes = [6, 3];
        if (p.asset_type === 'document') o.shapeProperties.borderRadius = 14;
      } else if (n.label === 'Field') {
        o.size = 7; o.font.size = 11; o.font.color = t.muted; o.font.face = 'JetBrains Mono';
        if (p.sensitivity === 'pii') { o.color.border = t.Source; o.borderWidth = 3; }
      } else if (n.label === 'Concept') {
        const ent = p.concept_kind === 'entity'; o.size = ent ? 16 : p.concept_kind === 'metric' ? 12 : 8; o.font.size = ent ? 13 : 11; if (!ent) o.font.color = t.muted;
      } else if (n.label === 'Term') { o.size = 11; o.font.size = 11; o.font.color = t.muted; }
      else if (n.label === 'Source') { o.size = 18; }
      return o;
    }
    function roleColor(role, t) {
      return role === 'metric' ? t.Metric : role === 'concepts' || role === 'concept' ? t.Concept : role === 'used' ? t.Field : role === 'lineage' ? t.lineage
        : role === 'term' ? t.Term : role === 'values' ? t.Term : t.Asset;
    }
    function styledNode(n, role, t) {
      const o = baseNode(n, t); o.title = tipEl(n.id);
      if (FAINT.has(role)) {
        o.opacity = 0.62;   // a search hit: visited, not chosen
        if (role === 'values') { o.color.border = t.Term; o.borderWidth = 3; }
      } else if (role === 'selected') {
        o.borderWidth = 3; o.color.border = t.Asset; o.color.background = mix(t.card, t.Asset, 0.12); o.font.color = t.ink;
      } else if (role === 'bridge') {
        o.borderWidth = 2; o.color.border = t.muted; o.color.background = t.card; o.shapeProperties.borderDashes = [6, 4]; o.font.color = t.muted; o.opacity = 0.9;
      } else if (role === 'join') {
        o.size = 8; o.color.background = t.Asset; o.color.border = mix(t.Asset, t.ink, 0.35); o.font.color = t.ink;
      } else if (role === 'metric') {
        o.shape = 'hexagon'; o.size = 22; o.color.background = t.Metric; o.color.border = mix(t.Metric, '#ffffff', 0.35); o.borderWidth = 3;
        o.font = { color: t.ink, face: 'Instrument Sans', size: 14, bold: { color: t.ink } }; o.label = n.props && n.props.name ? n.props.name : shortName(n);
        o.shadow = { enabled: true, color: rgba(t.Metric, 0.5), size: 24, x: 0, y: 0 };
      } else if (role === 'used') {
        o.size = 9; o.color.background = t.Field; o.color.border = mix(t.Field, t.ink, 0.35); o.borderWidth = 3; o.font.color = t.ink; o.font.size = 12;
      } else if (role === 'lineage') {
        o.size = 7; o.color.background = t.lineage; o.color.border = t.lineage; o.font.color = t.muted;
      }
      return o;
    }
    function edgeBase(l, t) {
      switch (l) {
        case 'REFERENCES': return { color: t.Asset, width: 1.4, arrow: true };
        case 'DERIVED_FROM': return { color: t.lineage, width: 2, dashes: [8, 5], arrow: true };
        case 'MAPPED_TO': return { color: t.Concept, width: 1.6, dashes: [2, 4], arrow: true };
        case 'PROPOSED': return { color: t.Concept, width: 1.6, dashes: [2, 6], arrow: true, opacity: 0.45 };
        case 'DEFINES': return { color: t.Term, width: 1.6, arrow: true };
        case 'RELATED_TO': return { color: t.Concept, width: 1.6, arrow: true, opacity: 0.8 };
        case 'HAS_ATTRIBUTE': return { color: t.line, width: 1.5, arrow: true };
        default: return { color: t.line, width: 1.2, arrow: false };
      }
    }
    function styledEdge(id, s, l, d, role, t) {
      const b = edgeBase(l, t);
      if (role === 'join') { b.width = 3.5; b.color = t.Asset; b.opacity = 1; }
      if (role === 'lineage') { b.width = 2.2; b.color = t.lineage; b.dashes = [8, 5]; }
      const cached = G && G.edges.get(`${s}|${l}|${d}`);
      const words = [EDGE_WORDS[l] || l];
      if (cached && cached.p) { const p = cached.p; ['origin', 'confidence', 'status', 'relation'].forEach(k => { if (p[k] !== undefined) words.push(`${k} ${esc(p[k])}`); });
        if (p.transform) words.push(`<span class="mono">${esc(p.transform)}</span>`); }
      const title = document.createElement('div'); title.innerHTML = words.join('<br>');
      const o = { id, from: s, to: d, width: b.width, dashes: b.dashes || false,
        color: { color: b.color, highlight: t.ink, hover: t.ink, opacity: b.opacity ?? 1 },
        arrows: { to: { enabled: !!b.arrow, scaleFactor: 0.6 } }, smooth: { type: 'continuous', roundness: 0.4 }, title };
      if (l === 'REFERENCES' && cached && cached.p && cached.p.origin === 'inferred' && role !== 'join') o.dashes = [10, 6];
      return o;
    }

    // ---- network --------------------------------------------------------------------------
    function ensureNetwork() {
      if (network || typeof vis === 'undefined' || !els.net) return !!network;
      if (!els.net.clientWidth || !els.net.clientHeight) return false;   // hidden: draw later, when shown
      if (!nodesDS) { nodesDS = new vis.DataSet([]); edgesDS = new vis.DataSet([]); }
      network = new vis.Network(els.net, { nodes: nodesDS, edges: edgesDS }, {
        autoResize: true,
        interaction: { hover: true, tooltipDelay: 150, multiselect: false, navigationButtons: false, zoomSpeed: 0.8, keyboard: false,
          hideEdgesOnDrag: false, hideEdgesOnZoom: false },
        nodes: { chosen: true }, edges: { chosen: true, selectionWidth: 1.5, hoverWidth: 1.5 },
        layout: { improvedLayout: false, randomSeed: 7 },
        // heavily damped, slow-moving physics: nodes glide into place and stop instead of jittering
        physics: { enabled: true, solver: 'barnesHut', minVelocity: 1.2, maxVelocity: 14, timestep: 0.35,
          barnesHut: { gravitationalConstant: -1700, centralGravity: 0.8, springLength: 76, springConstant: 0.04, damping: 0.62, avoidOverlap: 0.45 },
          stabilization: { enabled: false } },
      });
      network.on('click', ev => { if (ev.nodes[0]) showTip(ev.nodes[0], ev.pointer.DOM); else hideTip(); });
      network.on('dragStart', () => { hideTip(); userHeld = true; userMoved = true; network.setOptions({ physics: { enabled: false } }); });
      network.on('dragEnd', () => { userHeld = false; });
      network.on('zoom', () => { hideTip(); userMoved = true; });
      els.net.addEventListener('pointerdown', () => { userHeld = true; }, { passive: true });
      els.net.addEventListener('pointerup', () => { userHeld = false; }, { passive: true });
      els.net.addEventListener('pointercancel', () => { userHeld = false; }, { passive: true });
      network.on('stabilized', () => network.setOptions({ physics: { enabled: false } }));
      if (document.fonts) document.fonts.ready.then(() => network && network.redraw());
      if (nodesDS.length) { network.stabilize(reduced() ? 40 : 160); network.setOptions({ physics: { enabled: false } }); network.fit({ ...FIT, animation: false }); }
      return true;
    }
    function physicsOn() { if (network && !userHeld) { network.setOptions({ physics: { enabled: true } }); network.startSimulation(); } }
    function scheduleSettle() {
      clearTimeout(settleTimer);
      settleTimer = setTimeout(() => { if (network && !queue.length && !running) { network.setOptions({ physics: { enabled: false } }); fit(false); } }, SETTLE_MS);
    }
    // fit everything, but never zoom out so far that labels vanish: below that the view centres on the strong nodes.
    // Automatic fits stop as soon as the viewer has moved the view; `force` is the viewer's own Fit button.
    const FIT = { minZoomLevel: 0.62, maxZoomLevel: 1.25 };
    function fit(force) {
      if (!network) return;
      if (force) userMoved = false;
      if (userMoved || userHeld) return;
      const now = performance.now(); if (!force && now - fitAt < 450) return; fitAt = now;
      network.fit({ ...FIT, animation: reduced() ? false : { duration: 420 * paceScale(), easingFunction: 'easeInOutQuad' } });
    }
    function placeNear(urn, n) {
      if (!network) return {};
      let anchor = null;
      if (G) {
        const cand = [];
        if (n.label === 'Field') cand.push(G.parentOf.get(urn));
        for (const e of (G.in.get(urn) || []).concat(G.out.get(urn) || [])) cand.push(e.s === urn ? e.t : e.s);
        anchor = cand.find(c => c && drawn.has(c) && c !== urn) || null;
      }
      const a = Math.random() * Math.PI * 2;
      if (anchor) { const pos = network.getPositions([anchor])[anchor]; if (pos) { const r = 80 + Math.random() * 60; return { x: pos.x + r * Math.cos(a), y: pos.y + r * Math.sin(a) }; } }
      const c = network.getViewPosition(); const r = 120 + Math.random() * 120; return { x: c.x + r * Math.cos(a), y: c.y + r * Math.sin(a) };
    }

    // ---- pulse: grow then settle (a few DataSet updates driven by requestAnimationFrame) ------
    function pulse(urn, strength) {
      if (reduced()) return;
      const d = drawn.get(urn); if (!d || !nodesDS) return;
      const t = T(); const settled = styledNode(d.n, d.role, t); const col = roleColor(d.role, t);
      const isBox = settled.shape === 'box';
      const from = { size: settled.size * (1.9 * strength), borderWidth: settled.borderWidth + 4 * strength, shadowSize: 30 * strength, opacity: 1 };
      const to = { size: settled.size, borderWidth: settled.borderWidth, shadowSize: settled.shadow.enabled ? settled.shadow.size : 0, opacity: settled.opacity };
      tweens.set(urn, { t0: performance.now(), from, to, col, isBox, dur: (520 + 220 * strength) * paceScale() });
      if (!raf) raf = requestAnimationFrame(tick);
    }
    function tick(now) {
      raf = 0; const updates = []; const t = T();
      for (const [urn, tw] of tweens) {
        const d = drawn.get(urn); if (!d) { tweens.delete(urn); continue; }
        const k = Math.max(0, Math.min(1, (now - tw.t0) / tw.dur)), e = ease(k);   // a frame timestamp can precede t0
        const o = styledNode(d.n, d.role, t);
        const lerp = (a, b) => a + (b - a) * e;
        if (!tw.isBox) o.size = lerp(tw.from.size, tw.to.size);
        o.borderWidth = lerp(tw.from.borderWidth, tw.to.borderWidth);
        o.opacity = lerp(tw.from.opacity, tw.to.opacity);
        const sh = lerp(tw.from.shadowSize, tw.to.shadowSize);
        o.shadow = sh > 0.5 ? { enabled: true, color: rgba(tw.col, 0.55 * (1 - e) + (o.shadow.enabled ? 0.6 * e : 0)), size: sh, x: 0, y: 0 } : o.shadow;
        if (k >= 1) { tweens.delete(urn); updates.push(styledNode(d.n, d.role, t)); } else updates.push(o);
      }
      if (updates.length) nodesDS.update(updates);
      if (tweens.size) raf = requestAnimationFrame(tick);
      else if (network && !queue.length && !running) scheduleSettle();
    }

    // ---- adding nodes and edges ------------------------------------------------------------
    function addNode(urn, role, animate) {
      if (!urn || !RANK[role]) return false;
      if (!nodesDS) { nodesDS = new vis.DataSet([]); edgesDS = new vis.DataSet([]); }
      const have = drawn.get(urn);
      if (have) {
        if (RANK[role] <= RANK[have.role]) return false;
        have.role = role; nodesDS.update(styledNode(have.n, role, T()));
        if (animate) pulse(urn, role === 'metric' ? 1 : 0.7);
        if (role === 'selected' && !selectedTables.includes(urn)) selectedTables.push(urn);
        return true;
      }
      if (FAINT.has(role) && drawn.size >= MAX_NODES) return false;
      const n = nodeOf(urn);
      drawn.set(urn, { role, n });
      if (role === 'selected') selectedTables.push(urn);
      const o = styledNode(n, role, T()); Object.assign(o, placeNear(urn, n));
      nodesDS.add(o);
      if (animate) pulse(urn, role === 'metric' ? 1 : FAINT.has(role) ? 0.55 : 0.8);
      linkCached(urn);
      return true;
    }
    function edgeId(s, l, d) { return `${s}|${l}|${d}`; }
    function addEdge(s, l, d, role) {
      if (!s || !d || s === d || !drawn.has(s) || !drawn.has(d) || !edgesDS) return;
      const id = edgeId(s, l, d), rev = edgeId(d, l, s);
      if (edgesDS.get(rev) && !edgesDS.get(id)) { addEdge(d, l, s, role); return; }   // same relationship, other direction
      const cur = edgeRole.get(id);
      if (edgesDS.get(id)) { if (role && role !== cur) { edgeRole.set(id, role); edgesDS.update(styledEdge(id, s, l, d, role, T())); } return; }
      if (l === 'MAPPED_TO') { const pid = edgeId(s, 'PROPOSED', d); if (edgesDS.get(pid)) { edgesDS.remove(pid); edgeRole.delete(pid); } }
      edgeRole.set(id, role || null);
      edgesDS.add(styledEdge(id, s, l, d, role || null, T()));
    }
    // edges from the cached workspace graph between this node and the ones already drawn
    function linkCached(urn) {
      if (!G) return;
      for (const e of (G.out.get(urn) || []).concat(G.in.get(urn) || [])) {
        if (!EDGE_LABELS.has(e.l)) continue;
        const other = e.s === urn ? e.t : e.s; if (!drawn.has(other)) continue;
        if (e.l === 'PROPOSED' && edgesDS.get(edgeId(e.s, 'MAPPED_TO', e.t))) continue;   // the events already settled this meaning
        addEdge(e.s, e.l, e.t, e.l === 'DERIVED_FROM' ? 'lineage' : null);
      }
    }
    function conceptUrn(conceptId) { return (G && G.byConcept.get(conceptId)) || null; }
    function assetOf(urn) {
      if (G && G.parentOf.has(urn)) return G.parentOf.get(urn);
      const n = nodeOf(urn); if (n.label !== 'Field') return null;
      const i = urn.lastIndexOf('.'); return i > 0 ? urn.slice(0, i) : null;   // urn:kp:ws:src:table.column
    }
    function withAsset(urn, adds, links) { const a = assetOf(urn); if (a) { adds.push([a, 'tables']); links.push([a, 'HAS_FIELD', urn, null]); } }

    // ---- one streamed event -> nodes to add, edges to draw, one trail line ------------------
    function interpret(ev) {
      const adds = [], links = [], urns = [];
      const names = (xs, n = 3) => { const s = xs.map(x => x.name || x); return s.slice(0, n).join(', ') + (s.length > n ? ` + ${s.length - n} more` : ''); };
      const plural = (k, w) => `${k} ${w}${k === 1 ? '' : 's'}`;
      let text = '', kind = 'info';
      switch (ev.type) {
        case 'understand': {
          const a = ev.aspects || []; text = a.length ? `Understood: ${a.join(', ')}` : 'Understood the question'; kind = 'understand'; break; }
        case 'retrieve': {
          const hits = ev.hits || [];
          if (ev.stage === 'tables') { hits.forEach(h => { adds.push([h.urn, 'tables']); urns.push(h.urn); }); text = `Searched tables: ${names(hits)}`; kind = 'search'; }
          else if (ev.stage === 'columns') { hits.forEach(h => { adds.push([h.urn, 'columns']); urns.push(h.urn); if (h.asset) { adds.push([h.asset, 'tables']); links.push([h.asset, 'HAS_FIELD', h.urn, null]); } else withAsset(h.urn, adds, links); });
            text = `Searched columns: ${names(hits)}`; kind = 'search'; }
          else if (ev.stage === 'values') { hits.forEach(h => { adds.push([h.urn, 'values']); urns.push(h.urn); if (h.asset) { adds.push([h.asset, 'tables']); links.push([h.asset, 'HAS_FIELD', h.urn, null]); } else withAsset(h.urn, adds, links); });
            text = `Matched values: ${hits.slice(0, 3).map(h => `${h.name} holds "${(h.values || []).join('", "')}"`).join('; ')}`; kind = 'search'; }
          else if (ev.stage === 'concepts') {
            const terms = (ev.glossary || []).map(g => ({ name: g, id: G && G.termByName.get(String(g).toLowerCase()) })).filter(x => x.id);
            const labels = hits.map(h => {
              adds.push([h.urn, 'concepts']); urns.push(h.urn);
              const defs = terms.filter(tm => (G.out.get(tm.id) || []).some(e => e.l === 'DEFINES' && e.t === h.urn));
              defs.forEach(tm => { adds.push([tm.id, 'term']); links.push([tm.id, 'DEFINES', h.urn, null]); });
              (h.holders || []).slice(0, HOLDERS_PER_CONCEPT).forEach(hu => { adds.push([hu, 'holder']); links.push([hu, 'MAPPED_TO', h.urn, null]); withAsset(hu, adds, links); });
              return h.name + (defs.length ? ` (${defs.map(d => d.name).join(', ')})` : '');
            });
            text = `Matched concepts: ${names(labels)}`; kind = 'concept';
          } else { text = `Searched ${ev.stage}: ${names(hits)}`; kind = 'search'; hits.forEach(h => { adds.push([h.urn, 'columns']); urns.push(h.urn); }); }
          break; }
        case 'source': {
          const others = (ev.candidates || []).filter(c => c.source !== ev.source).map(c => c.source);
          text = `Chose source ${ev.source}${others.length ? ` over ${others.join(', ')}` : ''}`; kind = 'select'; break; }
        case 'metric': {
          if (ev.urn) { adds.push([ev.urn, 'metric']); urns.push(ev.urn); }
          for (const [cid, col] of Object.entries(ev.columns || {})) {
            const c = conceptUrn(cid);
            if (c) { adds.push([c, 'concepts']); if (ev.urn) links.push([ev.urn, 'RELATED_TO', c, null]); }
            if (col) { adds.push([col, 'used']); urns.push(col); if (c) links.push([col, 'MAPPED_TO', c, null]); withAsset(col, adds, links); }
          }
          (ev.tables || []).forEach(tu => { adds.push([tu, 'tables']); urns.push(tu); });
          text = ev.resolved ? `Resolved metric ${ev.name} = ${ev.expression}${(ev.tentative || []).length ? ' [meaning awaiting review]' : ''}`
            : `Could not resolve metric ${ev.name}${(ev.missing || []).length ? ` (missing ${ev.missing.join(', ')})` : ''}`;
          kind = 'metric'; break; }
        case 'select': {
          const bridges = new Set(ev.bridges || []);
          (ev.tables || []).forEach(tb => { adds.push([tb.urn, bridges.has(tb.urn) ? 'bridge' : 'selected']); urns.push(tb.urn); });
          (ev.joins || []).forEach(j => { adds.push([j.left, 'join']); adds.push([j.right, 'join']); urns.push(j.left, j.right);
            withAsset(j.left, adds, links); withAsset(j.right, adds, links); links.push([j.left, 'REFERENCES', j.right, 'join']); });
          const bn = [...bridges].map(b => nodeOf(b).props.name);
          text = `Chose ${plural((ev.tables || []).length, 'table')}, ${plural((ev.joins || []).length, 'join')}${bn.length ? ` (bridge: ${bn.join(', ')})` : ''}`;
          kind = 'select'; break; }
        case 'status': text = ev.text || ''; kind = 'status'; break;
        case 'plan': {
          text = ev.kind === 'multi' ? `Plan: ${ev.text || 'analysis'} — ${plural((ev.steps || []).length, 'step')}` : `Plan: ${ev.text || ev.kind || ''}`;
          kind = 'plan'; urns.push(...selectedTables); break; }
        case 'step': {
          if (ev.status === 'running') { currentStep = ev.id; text = `Step ${ev.id}: ${ev.question || ''}`; kind = 'step'; }
          else if (ev.status === 'done') { currentStep = null; text = `Ran step ${ev.id}: ${plural(ev.rows ?? 0, 'row')} in ${ev.ms ?? '?'} ms`; kind = 'done'; urns.push(...selectedTables); }
          else { currentStep = null; text = `Step ${ev.id} failed: ${ev.error || 'unknown error'}`; kind = 'bad'; }
          break; }
        case 'error': text = `Error: ${ev.message || 'unknown'}`; kind = 'bad'; break;
        default: return null;
      }
      return { text, kind, adds, links, urns };
    }
    // the final answer: its trace is authoritative (promotions to used/selected, lineage), then the closing lines
    function interpretAnswer(a) {
      const frames = [];
      const tr = a.trace || {}; const adds = [], links = [];
      const used = [], lineage = [];
      for (const n of tr.nodes || []) {
        const role = n.role === 'concept' ? 'concepts' : n.role;
        if (!RANK[role]) continue;
        adds.push([n.urn, role]);
        if (role === 'used') used.push(n.urn); if (role === 'lineage') lineage.push(n.urn);
        if (nodeOf(n.urn).label === 'Field' && !FAINT.has(role)) withAsset(n.urn, adds, links);
      }
      for (const e of tr.edges || []) links.push([e.src, e.label, e.dst, e.label === 'REFERENCES' ? 'join' : e.label === 'DERIVED_FROM' ? 'lineage' : null]);
      const nm = u => fullName(nodeOf(u));
      if (used.length) frames.push({ text: `Used ${used.length} column${used.length === 1 ? '' : 's'}: ${used.slice(0, 3).map(nm).join(', ')}${used.length > 3 ? ` + ${used.length - 3} more` : ''}`, kind: 'used', adds, links, urns: used });
      else frames.push({ text: 'Gathered what the answer touched', kind: 'used', adds, links, urns: (tr.nodes || []).map(n => n.urn) });
      if (lineage.length) frames.push({ text: `Traced lineage: ${lineage.slice(0, 3).map(nm).join(', ')}${lineage.length > 3 ? ` + ${lineage.length - 3} more` : ''}`, kind: 'lineage', adds: [], links: [], urns: lineage.concat(used) });
      const strong = () => [...drawn].filter(([, d]) => !FAINT.has(d.role)).map(([u]) => u);
      const closing = { ok: a.kind === 'multi' || (a.steps || []).length ? `Combined ${(a.steps || []).length} steps into one story` : 'Wrote the story',
        preview: 'Showed a preview (no model configured)', clarify: 'Asked a clarifying question', no_context: 'Found no matching context',
        needs_llm: 'Needs a configured model for this question', sql_failed: 'The query failed', llm_failed: 'The model failed', error: 'Something went wrong' };
      frames.push({ text: closing[a.status] || 'Finished', kind: a.status === 'ok' || a.status === 'preview' ? 'story' : 'bad', adds: [], links: [], urns: strong, step: null });
      return frames;
    }

    // ---- applying a frame (nodes + edges + trail line) ---------------------------------------
    function applyFrame(f, animate) {
      if (!f) return;
      ensureNetwork();
      let added = false;
      for (const [u, r] of f.adds) added = addNode(u, r, animate) || added;
      for (const [s, l, d, r] of f.links) addEdge(s, l, d, r);
      if (added && network) { physicsOn(); if (animate) fit(false); }
      const urns = typeof f.urns === 'function' ? f.urns() : (f.urns || []).filter(u => drawn.has(u));
      trailLine(f.text, f.kind, [...new Set(urns)], f.step === undefined ? currentStep : f.step);
      counts();
      if (network) scheduleSettle();
    }
    function trailLine(text, kind, urns, step) {
      if (!text) return;
      const entry = { text, kind, urns, step: step || null }; trail.push(entry);
      if (els.trail) {
        const li = document.createElement('li'); li.className = `tl ${kind}`;
        li.innerHTML = `<button type="button" class="tlb"${urns.length ? '' : ' data-empty="1"'} data-i="${trail.length - 1}"><i></i>${step ? `<span class="stp">${esc(step)}</span>` : ''}<span class="txt">${esc(text)}</span></button>`;
        els.trail.appendChild(li);
        els.trail.querySelectorAll('.tl.live').forEach(x => x.classList.remove('live')); li.classList.add('live');
        li.scrollIntoView({ block: 'nearest', behavior: reduced() ? 'auto' : 'smooth' });
      }
      onTrail(text, kind);
    }
    function counts() {
      let tables = 0, chosen = 0, joins = 0;
      for (const d of drawn.values()) { if (d.n.label === 'Asset') { tables++; if (d.role === 'selected' || d.role === 'bridge') chosen++; } }
      for (const r of edgeRole.values()) if (r === 'join') joins++;
      onCounts({ nodes: drawn.size, tables: chosen || tables, chosen, joins });
    }

    // ---- the queue: events arrive in a burst, the panel plays them at a human pace -----------
    function pump() {
      if (running) return; running = true; const myGen = gen;
      (async () => {
        G = await graphPromise;
        while (queue.length && myGen === gen) {
          const item = queue.shift();
          const frames = item.answer ? interpretAnswer(item.answer) : [interpret(item.ev)].filter(Boolean);
          for (const f of frames) {
            if (myGen !== gen) break;
            applyFrame(f, true);
            if (!reduced()) await new Promise(r => setTimeout(r, pace[0] + Math.random() * (pace[1] - pace[0])));
          }
        }
        if (myGen === gen) { running = false; if (network) scheduleSettle(); if (queue.length) pump(); else onIdle(); }
      })().catch(() => { running = false; });
    }

    // ---- click tooltip (hover tooltips come from vis itself) ----------------------------------
    function showTip(urn, dom) {
      if (!tip) { tip = document.createElement('div'); tip.className = 'ptip'; tip.setAttribute('role', 'status'); els.net.parentElement.appendChild(tip); }
      tip.innerHTML = tipHtml(urn); tip.hidden = false;
      const box = els.net.getBoundingClientRect(), W = tip.offsetWidth || 240, H = tip.offsetHeight || 60;
      tip.style.left = Math.max(6, Math.min(box.width - W - 6, dom.x + 12)) + 'px';
      tip.style.top = Math.max(6, Math.min(box.height - H - 6, dom.y + 12)) + 'px';
    }
    function hideTip() { if (tip) tip.hidden = true; }

    // ---- public API -------------------------------------------------------------------------
    const api = {
      load(ws, key) { graphPromise = ws ? loadGraph(ws, key || '') : Promise.resolve(null); graphPromise.then(g => { if (g) G = g; }); return graphPromise; },
      reset() {
        gen++; queue = []; running = false; currentStep = null; trail = []; selectedTables.length = 0; userMoved = false;
        clearTimeout(settleTimer); if (raf) cancelAnimationFrame(raf); raf = 0; tweens.clear();
        drawn.clear(); edgeRole.clear(); hideTip();
        if (nodesDS) { nodesDS.clear(); edgesDS.clear(); }
        if (els.trail) els.trail.innerHTML = '';
        if (network) network.setOptions({ physics: { enabled: true } });
        counts();
      },
      push(ev) { if (!ev) return; queue.push(ev.type === 'answer' ? { answer: ev } : { ev }); pump(); },
      rebuild(answer, storedTrail) {
        api.reset(); const myGen = gen;
        return graphPromise.then(g => {
          if (myGen !== gen) return; G = g || G;
          const frames = interpretAnswer(answer || {});   // no pulses, no pacing: everything lands at once
          const allAdds = [], allLinks = [];
          frames.forEach(f => { allAdds.push(...f.adds); allLinks.push(...f.links); });
          ensureNetwork();
          for (const [u, r] of allAdds) addNode(u, r, false);
          for (const [s, l, d, r] of allLinks) addEdge(s, l, d, r);
          if (storedTrail && storedTrail.length) storedTrail.forEach(t => trailLine(t.text, t.kind, (t.urns || []).filter(u => drawn.has(u)), t.step));
          else frames.forEach(f => trailLine(f.text, f.kind, [...new Set((typeof f.urns === 'function' ? f.urns() : f.urns).filter(u => drawn.has(u)))], null));
          counts();
          if (network) { network.stabilize(reduced() ? 40 : 200); network.setOptions({ physics: { enabled: false } }); network.fit({ ...FIT, animation: false }); }
        });
      },
      focus(urns) {
        const ids = (urns || []).filter(u => drawn.has(u)); if (!ids.length || !ensureNetwork()) return;
        hideTip(); network.selectNodes(ids, false);
        ids.forEach(u => pulse(u, 0.8));
        network.fit({ nodes: ids, minZoomLevel: 0.4, maxZoomLevel: 1.4, animation: reduced() ? false : { duration: 450, easingFunction: 'easeInOutQuad' } });
      },
      restyle() {
        if (!nodesDS) return; const t = T();
        nodesDS.update([...drawn].map(([u, d]) => styledNode(d.n, d.role, t)));
        edgesDS.update(edgesDS.getIds().map(id => { const [s, l, d] = id.split('|'); return styledEdge(id, s, l, d, edgeRole.get(id) || null, t); }));
      },
      resize() { if (!ensureNetwork()) return; network.setSize('100%', '100%'); network.redraw(); fit(true); },
      show() { if (ensureNetwork()) { network.setSize('100%', '100%'); network.redraw(); fit(true); } },
      fit() { fit(true); },
      setSpeed(name) { pace = PACES[name] || PACES.normal; },
      speed() { return Object.keys(PACES).find(k => PACES[k] === pace) || 'normal'; },
      getTrail() { return trail.slice(); },
      trailEntry(i) { return trail[i] || null; },
      hideTip,
      size() { return drawn.size; },
      nodeName(urn) { return fullName(nodeOf(urn)); },
    };
    if (els.trail) els.trail.addEventListener('click', ev => {
      const b = ev.target.closest('button[data-i]'); if (!b) return;
      const e = trail[+b.dataset.i]; if (!e) return;
      els.trail.querySelectorAll('.tl.live').forEach(x => x.classList.remove('live')); b.parentElement.classList.add('live');
      api.focus(e.urns);
    });
    document.addEventListener('keydown', ev => { if (ev.key === 'Escape') hideTip(); });
    return api;
  }

  window.KPGraphPanel = { create, loadGraph };
})();
