// SVG primitives. Every SVG is drawn at a fixed pixel size (viewBox = width × height), so chart text
// stays at its CSS size (10.5 px) whatever the tile width.
import {hint} from './ui.js';

export const ink = '#f5f5f5', soft = '#c8c8c8', muted = '#8d8d8d', faint = '#5e5e5e', grid = '#242424';
export const tones = {robust: '#82d9bd', tentative: '#e2bd72', none: soft};
export const sideColor = (side, tone) => side === 'input' ? muted : (tones[tone] ?? soft);

export function shape(s, name, attrs) {
  const e = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attrs)) e.setAttribute(key, value);
  s.append(e);
  return e;
}
export function svg(host, width, height, label) {
  const w = Math.max(120, Math.floor(width));
  const s = shape(host, 'svg', {viewBox: `0 0 ${w} ${height}`, width: w, height, role: 'img', 'aria-label': label});
  s.style.width = w + 'px';
  s.style.height = height + 'px';
  return s;
}
export function text(s, x, y, value, attrs = {}) {
  const label = shape(s, 'text', {x, y, ...attrs});
  label.textContent = value;
  return label;
}
export const line = (s, x1, y1, x2, y2, stroke, attrs = {}) => shape(s, 'line', {x1, y1, x2, y2, stroke, ...attrs});
export const circle = (s, x, y, r, fill, stroke) => shape(s, 'circle', {cx: x, cy: y, r, fill, stroke, 'stroke-width': 1.6});
export const scale = (low, high, start, end) => x => start + (end - start) * (x - low) / (high - low || 1);
export function domain(values, minPad = .008) {
  const lo = Math.min(...values), hi = Math.max(...values);
  const pad = Math.max((hi - lo) * .12, minPad);
  return [lo - pad, hi + pad];
}
export function yGrid(s, limits, Y, left, right) {
  const [low, high] = limits;
  for (const n of [low, (low + high) / 2, high]) {
    line(s, left, Y(n), right, Y(n), grid);
    text(s, left - 5, Y(n) + 3, n.toFixed(2), {'text-anchor': 'end'});
  }
}

// Held-out error lines. series: [{label, color, points: [{x, y, se?, band?, ring?}]}]
export function lineChart(host, {width, height = 168, series, xs, xFormat, xLabel, baseline, baselineLabel, label}) {
  const values = [];
  for (const sr of series) for (const p of sr.points) {
    values.push(p.y - (p.se ?? 0), p.y + (p.se ?? 0));
    if (p.band) values.push(...p.band);
  }
  if (Number.isFinite(baseline)) values.push(baseline);
  if (!values.length) return null;
  const left = 34, right = width - 8, top = 8, bottom = height - (xLabel ? 32 : 18);
  const s = svg(host, width, height, label);
  const limits = domain(values), Y = scale(...limits, bottom, top);
  const X = scale(xs[0], xs.at(-1), left + 10, right - 10);
  yGrid(s, limits, Y, left, right);
  for (const x of xs) text(s, X(x), bottom + 16, xFormat(x), {'text-anchor': 'middle'});
  if (xLabel) text(s, right, height - 3, xLabel, {'text-anchor': 'end'});
  if (Number.isFinite(baseline)) {
    hint(line(s, left, Y(baseline), right, Y(baseline), faint, {'stroke-dasharray': '5 4', 'stroke-width': 1.2}),
      baselineLabel + ' · ' + baseline.toFixed(2));
  }
  series.forEach((sr, j) => {
    const off = series.length > 1 ? (j ? 3 : -3) : 0;
    const band = sr.points.filter(p => p.band);
    if (band.length > 1) {
      const upper = band.map(p => (X(p.x) + off) + ',' + Y(p.band[1]));
      const lower = band.slice().reverse().map(p => (X(p.x) + off) + ',' + Y(p.band[0]));
      shape(s, 'polygon', {points: upper.concat(lower).join(' '), fill: sr.color, opacity: .12});
    }
    shape(s, 'polyline', {points: sr.points.map(p => (X(p.x) + off) + ',' + Y(p.y)).join(' '),
      stroke: sr.color, fill: 'none', 'stroke-width': 1.8});
    for (const p of sr.points) {
      const x = X(p.x) + off;
      if (p.se != null) {
        line(s, x, Y(p.y - p.se), x, Y(p.y + p.se), sr.color, {opacity: .8});
        for (const b of [p.y - p.se, p.y + p.se]) line(s, x - 3, Y(b), x + 3, Y(b), sr.color);
      }
      if (p.ring) circle(s, x, Y(p.y), 6.5, 'none', sr.color);
      hint(circle(s, x, Y(p.y), 3.3, sr.color, sr.color), p.tip);
    }
  });
  return s;
}

// Decision tree drawn from display labels only: split names, edge wording and observed leaf counts.
export function tree(host, width, view, options) {
  if (!view?.tree) return null;
  const leaves = view.rows, rowH = 62, leafW = Math.min(190, Math.max(130, width * .42)), leafX = width - leafW - 2;
  const s = svg(host, width, leaves.length * rowH, view.label + ' tree');
  function layout(branch, depth) {
    const kids = (branch.kids ?? []).map(child => layout(child, depth + 1));
    const y = kids.length ? (kids[0].y + kids.at(-1).y) / 2 : 28 + branch.leaf * rowH;
    return {branch, depth, kids, y};
  }
  const root = layout(view.tree, 0);
  const maxDepth = n => n.kids.length ? 1 + Math.max(...n.kids.map(maxDepth)) : 0;
  const step = (leafX - 8) / Math.max(1, maxDepth(root));
  const splitW = Math.min(118, step * .55);
  function draw(n) {
    if (!n.kids.length) return;
    const x = n.depth * step + 1;
    for (const child of n.kids) {
      const dest = child.kids.length ? child.depth * step + 1 : leafX;
      const mid = (x + splitW + dest) / 2;
      shape(s, 'path', {d: `M ${x + splitW} ${n.y} C ${mid} ${n.y}, ${mid} ${child.y}, ${dest} ${child.y}`,
        fill: 'none', stroke: faint, 'stroke-width': 1.4});
      const edge = child.branch.edge ?? '';
      const cap = Math.max(4, Math.floor((dest - x - splitW) / 5.6));
      hint(text(s, dest - 4, child.y - 6, edge.length > cap ? edge.slice(0, cap - 1) + '…' : edge, {'text-anchor': 'end'}), edge);
      draw(child);
    }
    shape(s, 'rect', {x, y: n.y - 12, width: splitW, height: 24, rx: 2, fill: '#090909', stroke: '#343434'});
    const name = n.branch.split, cap = Math.floor(splitW / 5.8);
    hint(text(s, x + 5, n.y + 4, name.length > cap ? name.slice(0, cap - 1) + '…' : name, {class: 'ink'}), name);
  }
  draw(root);
  leaves.forEach((leaf, i) => {
    const y = 6 + i * rowH, group = shape(s, 'g', {});
    shape(group, 'rect', {x: leafX, y, width: leafW, height: 44, rx: 2, fill: '#050505',
      stroke: i === view.featured ? soft : '#343434'});
    let x = leafX + 7;
    const barW = leafW - 14;
    leaf.counts.forEach((n, k) => {
      const w = leaf.n ? n / leaf.n * barW : 0;
      if (w > 0) shape(group, 'rect', {x, y: y + 8, width: Math.max(0, w - 1), height: 8, fill: options[k].color});
      x += w;
    });
    text(group, leafX + 7, y + 34, leaf.counts.map((n, k) => n).join(' · ') + '  of ' + leaf.n, {class: 'ink'});
    hint(group, [leaf.text, ...options.map((o, k) => o.label + ': ' + leaf.counts[k] + ' of ' + leaf.n)].join('\n'));
  });
  return s;
}
