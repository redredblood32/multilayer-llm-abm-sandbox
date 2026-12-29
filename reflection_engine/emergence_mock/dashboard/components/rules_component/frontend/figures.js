// Evidence tiles for the selected menu. Fixed-size tiles, fixed-size SVGs, payload values only.
import {node, hint} from './ui.js';
import {svg, shape, text, line, circle, domain, scale, lineChart, sideColor, faint, muted} from './charts.js';

const CHART_H = 122;
let shuffleTile = null, shuffleCard = null, shuffleId = null;

function tile(host, title, sub, tip) {
  const box = node(host, 'article', null, 'fig');
  const head = node(box, 'div', null, 'fig-head');
  hint(node(head, 'h3', title), (sub ? sub[0].toUpperCase() + sub.slice(1) + '.\n' : '') + tip);
  if (sub) node(head, 'span', sub, 'fig-sub');
  return box;
}
// Content-box width, so a fixed-size SVG never overflows its tile.
function width(box) {
  const css = getComputedStyle(box);
  return Math.max(160, Math.floor(box.clientWidth - parseFloat(css.paddingLeft) - parseFloat(css.paddingRight)) - 2);
}
const empty = (box, words) => node(box, 'p', words, 'fig-empty');

// Interval rows around a dashed zero line: label | plot | glyph | value.
export function intervalPlot(host, w, rows, {pp = false, rowH = 26, stacked = false} = {}) {
  if (!rows.length) return;
  const valued = rows.some(r => r.value);
  const left = stacked ? 4 : Math.min(132, Math.max(92, w * .36)), right = w - (valued ? 74 : 20);
  const s = svg(host, w, rows.length * rowH + 18, pp ? 'Cited item effects in percentage points' : 'Gain intervals');
  const values = rows.flatMap(r => r.interval ?? []).concat([0]);
  let limits = domain(values, pp ? 2 : .008);
  if (pp) limits = [Math.max(-100, limits[0]), Math.min(100, limits[1])];
  const X = scale(...limits, left, right), bottom = rows.length * rowH;
  line(s, X(0), 0, X(0), bottom, faint, {'stroke-dasharray': '3 3'});
  const ticks = [limits[0], limits[1]].map((v, i) => {
    const label = pp ? (v > 0 ? '+' : '') + Math.round(v) + ' pp' : v.toFixed(2);
    const edge = X(v), span = label.length * 6;
    return {v, label, x: edge, a: i ? edge - span : edge, b: i ? edge : edge + span, anchor: i ? 'end' : 'start'};
  });
  const zeroLabel = pp ? '0 pp' : '0.00', zeroHalf = zeroLabel.length * 3;
  if (ticks[0].b + 8 > ticks[1].a)
    ticks.splice(0, 2, {v: 0, label: zeroLabel, x: X(0), anchor: 'middle'});
  else if (ticks.every(t => X(0) + zeroHalf + 8 < t.a || X(0) - zeroHalf - 8 > t.b))
    ticks.push({v: 0, label: zeroLabel, x: X(0), anchor: 'middle'});
  for (const t of ticks) text(s, t.x, bottom + 13, t.label, {'text-anchor': t.anchor});
  rows.forEach((r, i) => {
    const g = shape(s, 'g', {}), y = i * rowH + rowH / 2 + (stacked ? 6 : 0);
    const cap = Math.floor(((stacked ? w : left) - 14) / 5.6);
    const clamp = v => Math.max(limits[0], Math.min(limits[1], v));
    if (r.key) shape(g, 'rect', {x: 0, y: y - 4, width: 8, height: 8, rx: 1, fill: r.key});
    const label = r.label.length > cap ? r.label.slice(0, cap - 1) + '…' : r.label;
    text(g, r.key ? 13 : 0, stacked ? y - 9 : y + 4, label, {class: 'ink'});
    if (r.interval && Number.isFinite(r.point)) {
      const [a, b] = r.interval.map(clamp);
      line(g, X(a), y, X(b), y, r.color, {'stroke-width': 2, opacity: r.status === 'pass' ? 1 : .8});
      for (const v of [a, b]) line(g, X(v), y - 4, X(v), y + 4, r.color);
      circle(g, X(clamp(r.point)), y, 4, r.status === 'pass' ? r.color : '#050505', r.color);
    }
    const glyph = r.status === 'pass' ? '✓' : r.status === 'part' ? '◐' : '✗';
    text(g, right + 10, y + 4, glyph, {class: 'g-' + r.status});
    if (r.value) text(g, right + 24, y + 4, r.value, {class: 'ink'});
    hint(g, r.tip);
  });
}

function sizes(host, stats) {
  const box = tile(host, 'Error by tree size', 'lower is better · ring = chosen',
    'Held-out error at each tree size. The ring marks the chosen size; the whisker is ±1 SE there. Dashed: guessing the commonest choice.');
  const series = stats.sizes.series.map(sr => ({label: sr.label, color: sideColor(sr.rule, stats.tone),
    points: sr.values.map((y, x) => ({x, y, ring: x === sr.chosen, se: x === sr.chosen ? sr.se : null,
      tip: sr.label + ' · size ' + x + ' · error ' + y.toFixed(2) + (x === sr.chosen ? ' · chosen' + (sr.se != null ? ' · SE ' + sr.se.toFixed(2) : '') : '')}))}));
  if (!series.length) return empty(box, 'Not recorded for this result.');
  const xs = [0, 1, 2, 3].filter(x => series.some(sr => sr.points.some(p => p.x === x)));
  lineChart(box, {width: width(box), height: CHART_H, series, xs: xs.length > 1 ? xs : [0, 1], xFormat: x => 'size ' + x,
    baseline: stats.sizes.baseline, baselineLabel: 'Guessing the commonest choice', label: 'Held-out error by tree size'});
}

function curve(host, stats) {
  const box = tile(host, 'Learning curve', 'flat at the end = enough agents',
    'Held-out error with 50, 75 and 100% of agents, with the 10–90% band where recorded.');
  if (!stats.curve.series.length) return empty(box, 'Not recorded for this result.');
  const series = stats.curve.series.map(sr => ({label: sr.label, color: sideColor(sr.rule, stats.tone),
    points: sr.points.map(p => ({x: p.x, y: p.mean, band: p.band,
      tip: sr.label + ' · ' + Math.round(p.x * 100) + '% of agents' + (p.persons ? ' (' + p.persons + ')' : '') + ' · error ' + p.mean.toFixed(2)}))}));
  const xs = [...new Set(series.flatMap(sr => sr.points.map(p => p.x)))].sort((a, b) => a - b);
  lineChart(box, {width: width(box), height: CHART_H, series, xs, xFormat: x => Math.round(x * 100) + '%',
    label: 'Held-out error by share of agents'});
}

function gains(host, stats) {
  const box = tile(host, 'Gain over simpler models', 'right of zero = the reasons help',
    'How much the output rule lowers held-out error against a simpler model, with its interval.');
  if (!stats.gains.length) return empty(box, 'No gain was computed for this menu.');
  const color = sideColor('output', stats.tone);
  intervalPlot(box, width(box), stats.gains.map(g => ({...g, value: g.text.split(' (')[0], color})), {rowH: 40, stacked: true});
}

function histogram(host, w, t, color) {
  const h = t.hist, height = CHART_H - 20, base = height - 18;
  const s = svg(host, w, height, t.label + ' shuffle distribution');
  const lo = Math.min(h.edges[0], t.observed), hi = Math.max(h.edges.at(-1), t.observed);
  const X = scale(lo, hi, 4, w - 4), Y = scale(0, Math.max(1, ...h.counts), base, 14);
  h.counts.forEach((n, i) => {
    const x = X(h.edges[i]);
    shape(s, 'rect', {x, y: Y(n), width: Math.max(.5, X(h.edges[i + 1]) - x - .5), height: base - Y(n), fill: '#343434'});
  });
  const x = X(t.observed);
  line(s, x, 10, x, base + 1, color, {'stroke-width': 1.8});
  text(s, 4, height - 3, h.edges[0].toFixed(2));
  text(s, w - 4, height - 3, h.edges.at(-1).toFixed(2), {'text-anchor': 'end'});
  const right = x < w / 2;
  text(s, x + (right ? 5 : -5), 9, 'observed ' + t.observed.toFixed(2), {'text-anchor': right ? 'start' : 'end', class: 'ink'});
}

function drawShuffle() {
  if (!shuffleTile) return;
  const stats = shuffleCard.stats, box = shuffleTile;
  box.querySelector('.fig-body')?.remove();
  const body = node(box, 'div', null, 'fig-body');
  const runs = stats.shuffles.filter(t => t.hist);
  const t = runs.find(r => r.id === shuffleId) ?? runs[0];
  if (!t) return empty(body, 'No shuffle test ran for this menu.');
  const chips = node(body, 'div', null, 'chips');
  chips.setAttribute('role', 'group');
  chips.setAttribute('aria-label', 'Shuffle test shown');
  for (const r of runs) {
    const b = hint(node(chips, 'button', r.chip, 'chip' + (r.id === t.id ? ' on' : '')), r.label);
    b.type = 'button';
    b.setAttribute('aria-pressed', String(r.id === t.id));
    b.onclick = () => { shuffleId = r.id; drawShuffle(); };
  }
  hint(body, t.text + '\n' + t.tip);
  histogram(body, width(box), t, sideColor(t.rule, stats.tone));
}
export function showShuffle(c, id) {
  if (c !== shuffleCard) return;
  shuffleId = id;
  drawShuffle();
  shuffleTile?.scrollIntoView({block: 'nearest', behavior: 'smooth'});
}
function shuffles(host, c) {
  shuffleTile = tile(host, 'Shuffle test', 'left tail = better than chance',
    'Each test shuffles one part of the data and refits. The bars are the shuffled errors; the line is the real error. Click a check to show its test.');
  if (shuffleCard?.id !== c.id) shuffleId = c.stats.shuffle;
  shuffleCard = c;
  drawShuffle();
}

function models(host, stats) {
  const box = tile(host, 'Which information predicts best', 'held-out error · lower is better',
    'Held-out error of each kind of information at its chosen tree size. The dashed line is guessing the commonest choice.');
  const rows = stats.models.rows;
  if (!rows.length) return empty(box, 'Not recorded for this result.');
  const [lo, hi] = domain(rows.map(r => r.value), .02);
  const pos = v => ((v - lo) / (hi - lo || 1) * 100).toFixed(2) + '%';
  const list = node(box, 'div', null, 'mrows');
  for (const r of rows) {
    const row = node(list, 'div', null, 'mrow');
    hint(node(row, 'span', r.name, 'mname'), r.tip);
    const track = node(row, 'span', null, 'track');
    if (Number.isFinite(stats.models.baseline)) node(track, 'i', null, 'base').style.left = pos(stats.models.baseline);
    const dot = node(track, 'b', null, 'dot');
    dot.style.left = pos(r.value);
    dot.style.background = r.key === 'C' ? sideColor('output', stats.tone) : r.key === '0' ? faint : muted;
    node(row, 'span', r.text, 'num');
  }
}

function items(host, stats) {
  const box = tile(host, 'Cited items', stats.items.summary,
    'For each item agents cited: how much more often citing it went with the choice it favours, in percentage points, with its interval and q.'
    + (stats.items.untested_tip ? '\n\n' + stats.items.untested_tip : ''));
  if (!stats.items.rows.length) return empty(box, 'No cited item had enough agents to test.');
  intervalPlot(box, width(box), stats.items.rows.map(r => ({...r, label: r.item, key: r.color, color: r.color})),
    {pp: true, rowH: 24});
}

function key(host, stats) {
  const k = node(host, 'div', null, 'chart-key');
  for (const [s, label] of [['input', 'Input rule'], ['output', 'Output rule']]) {
    const span = node(k, 'span');
    node(span, 'i').style.background = sideColor(s, stats.tone);
    node(span, 'span', label);
  }
  const base = node(k, 'span');
  node(base, 'i', null, 'dash');
  node(base, 'span', 'Guessing the commonest choice');
}

// Left column under the cohort grid: the two menu-wide comparisons.
export function side(host, c) {
  host.replaceChildren();
  if (!c.stats) return;
  models(host, c.stats);
  items(host, c.stats);
}

// Left-column evidence grid: how the chosen rule was fitted and tested.
export function evidence(host, c) {
  host.replaceChildren();
  if (!c.stats) return;
  const head = node(host, 'div', null, 'ev-head');
  key(head, c.stats);
  const tiles = node(host, 'div', null, 'tiles');
  sizes(tiles, c.stats);
  curve(tiles, c.stats);
  gains(tiles, c.stats);
  shuffles(tiles, c);
}
