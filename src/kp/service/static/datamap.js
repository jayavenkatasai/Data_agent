/* A map of a workspace's tables and the joins between them, drawn as SVG and laid out with a small
   force-directed simulation (Fruchterman-Reingold). Tables grow out from the centre and settle once when the map
   opens; with reduced motion they appear already settled. Circle size follows the number of columns; a table whose
   rows were mapped to an entity is drawn in the table colour, one not mapped yet in grey. Each table links to its
   page in the data catalog.

   KPDataMap.render(svg, tables, { href(table) -> url, maxLabels }) -> { tables, joins } */
(function () {
  const NS = 'http://www.w3.org/2000/svg';
  let W = 640, H = 340;  // set per render: wide on desktops, tall on phones
  const PAD = 34;
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const el = (name, attrs, parent) => {
    const n = document.createElementNS(NS, name);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };

  function graphOf(tables) {
    const index = new Map(tables.map((t, i) => [t.urn, i]));
    const seen = new Set(), edges = [];
    tables.forEach((t, i) => (t.fields || []).forEach(f => (f.references || []).forEach(ref => {
      const j = index.get(ref);
      if (j === undefined || j === i) return;
      const key = i < j ? `${i}:${j}` : `${j}:${i}`;
      if (!seen.has(key)) { seen.add(key); edges.push([i, j]); }
    })));
    return edges;
  }

  function simulation(nodes, edges) {
    const n = nodes.length, k = Math.sqrt(((W - 2 * PAD) * (H - 2 * PAD)) / Math.max(n, 1)) * 1.05;
    let temp = W / 9;
    // start bunched near the centre, spread by a fixed angle per node so every load draws the same picture
    nodes.forEach((p, i) => { const a = i * 2.39996, r = 6 + 4 * Math.sqrt(i); p.x = W / 2 + Math.cos(a) * r; p.y = H / 2 + Math.sin(a) * r; });
    return function step() {
      const dx = new Float64Array(n), dy = new Float64Array(n);
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
        let x = nodes[i].x - nodes[j].x, y = nodes[i].y - nodes[j].y; const d = Math.hypot(x, y) || 0.01;
        const f = (k * k) / d; x /= d; y /= d;
        dx[i] += x * f; dy[i] += y * f; dx[j] -= x * f; dy[j] -= y * f;
      }
      for (const [a, b] of edges) {
        let x = nodes[a].x - nodes[b].x, y = nodes[a].y - nodes[b].y; const d = Math.hypot(x, y) || 0.01;
        const f = (d * d) / k; x /= d; y /= d;
        dx[a] -= x * f; dy[a] -= y * f; dx[b] += x * f; dy[b] += y * f;
      }
      for (let i = 0; i < n; i++) {
        dx[i] += (W / 2 - nodes[i].x) * 0.18; dy[i] += (H / 2 - nodes[i].y) * 0.42;  // gentle gravity, stronger vertically: the map is wide
        const d = Math.hypot(dx[i], dy[i]) || 0.01, m = Math.min(d, temp);
        const r = nodes[i].r + 2;
        nodes[i].x = Math.max(PAD + r, Math.min(W - PAD - r, nodes[i].x + (dx[i] / d) * m));
        nodes[i].y = Math.max(PAD + r, Math.min(H - PAD - r - 12, nodes[i].y + (dy[i] / d) * m));
      }
      // keep circles and the labels under them apart: a direct nudge, so hubs cannot pile their neighbours on top of each other
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
        const x = nodes[j].x - nodes[i].x, y = nodes[j].y - nodes[i].y, d = Math.hypot(x, y) || 0.01;
        const min = nodes[i].r + nodes[j].r + (Math.abs(y) < 18 ? 46 : 22);
        if (d < min) { const push = (min - d) / 2, ux = x / d, uy = y / d; nodes[i].x -= ux * push; nodes[i].y -= uy * push; nodes[j].x += ux * push; nodes[j].y += uy * push; }
      }
      temp = Math.max(temp * 0.955, 0.4);
    };
  }

  function render(svg, tables, opts = {}) {
    const href = opts.href || (() => '#');
    const narrow = (svg.getBoundingClientRect().width || 640) < 520;
    [W, H] = narrow ? [380, 480] : [640, 340];
    const list = tables.slice(0, opts.limit || 60);
    const edges = graphOf(list);
    const degree = new Array(list.length).fill(0);
    edges.forEach(([a, b]) => { degree[a]++; degree[b]++; });
    const nodes = list.map((t, i) => ({ t, r: Math.min(18, 5 + Math.sqrt(t.columns || (t.fields || []).length || 1) * 2.2), deg: degree[i] }));
    // label the most connected tables first; the rest keep their name in a tooltip
    const labelled = new Set(nodes.map((n, i) => [i, n.deg * 3 + (n.t.columns || 0)]).sort((a, b) => b[1] - a[1]).slice(0, opts.maxLabels || 18).map(x => x[0]));

    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = '';
    const gEdges = el('g', { class: 'm-edges' }, svg), gNodes = el('g', { class: 'm-nodes' }, svg);
    const lines = edges.map(([a, b]) => el('line', { class: 'm-edge', 'data-a': a, 'data-b': b }, gEdges));
    const groups = nodes.map((n, i) => {
      const a = el('a', { href: href(n.t), class: 'm-node' + (n.t.mapping ? ' mapped' : ''), 'data-i': i }, gNodes);
      el('title', {}, a).textContent = `${n.t.business_name || n.t.name} (${n.t.qualified_name || n.t.name}): ${n.t.columns || 0} columns`
        + (n.deg ? `, joined to ${n.deg} other table${n.deg === 1 ? '' : 's'}` : '') + (n.t.mapping ? `, means ${n.t.mapping.concept_id}` : '');
      el('circle', { r: n.r }, a);
      if (labelled.has(i)) {
        const label = String(n.t.business_name || n.t.name);
        el('text', { 'text-anchor': 'middle', dy: n.r + 13 }, a).textContent = label.length > 22 ? label.slice(0, 21) + '…' : label;
      }
      return a;
    });
    const draw = () => {
      nodes.forEach((n, i) => groups[i].setAttribute('transform', `translate(${n.x.toFixed(1)} ${n.y.toFixed(1)})`));
      lines.forEach((l, k) => { const [a, b] = edges[k]; l.setAttribute('x1', nodes[a].x.toFixed(1)); l.setAttribute('y1', nodes[a].y.toFixed(1)); l.setAttribute('x2', nodes[b].x.toFixed(1)); l.setAttribute('y2', nodes[b].y.toFixed(1)); });
    };
    // hovering a table lights up its joins and neighbours
    const neighbours = nodes.map(() => new Set());
    edges.forEach(([a, b]) => { neighbours[a].add(b); neighbours[b].add(a); });
    const focus = i => {
      svg.classList.toggle('focusing', i !== null);
      groups.forEach((g, j) => g.classList.toggle('on', i !== null && (j === i || neighbours[i].has(j))));
      lines.forEach((l, k) => l.classList.toggle('on', i !== null && edges[k].includes(i)));
    };
    groups.forEach((g, i) => {
      g.addEventListener('mouseenter', () => focus(i)); g.addEventListener('focus', () => focus(i));
      g.addEventListener('mouseleave', () => focus(null)); g.addEventListener('blur', () => focus(null));
    });

    const step = simulation(nodes, edges);
    const STEPS = 150;
    if (reduced()) { for (let s = 0; s < STEPS; s++) step(); draw(); return { tables: list.length, joins: edges.length }; }
    let s = 0;
    const frame = () => { step(); s++; if (s % 2 === 0 || s >= STEPS) draw(); if (s < STEPS) requestAnimationFrame(frame); };
    draw(); requestAnimationFrame(frame);
    return { tables: list.length, joins: edges.length };
  }

  window.KPDataMap = { render };
})();
