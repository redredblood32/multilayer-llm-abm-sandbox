// Decision rules board: pick a cohort, read each rule with its own checks, then the evidence tiles.
// Every value comes from payload(); nothing is parsed or chosen here.
import {node, hint, setupTips, splitBar, legend} from './ui.js';
import {evidence, side, showShuffle} from './figures.js';

const $ = id => document.getElementById(id);
let model, revision, selected, request, drawnWidth = 0;
const send = (type, data) => parent.postMessage({isStreamlitMessage: true, type: 'streamlit:' + type, ...data}, '*');
const card = id => model.cards.find(c => c.id === id);
const storeKey = () => 'rules-selected:' + model.run_id;
function remember(id) { try { sessionStorage.setItem(storeKey(), id); } catch (e) { /* storage unavailable */ } }
function recall() { try { return sessionStorage.getItem(storeKey()); } catch (e) { return null; } }

function cellButton(host, c, r, f) {
  const b = node(host, 'button', null, 'cell-btn s-' + c.status.key);
  b.type = 'button';
  b.dataset.card = c.id;
  b.dataset.r = r;
  b.dataset.f = f;
  b.setAttribute('aria-label', c.title.text + ': ' + c.status.label + (c.world_badge ? ', ' + c.world_badge.label : ''));
  b.setAttribute('aria-pressed', 'false');
  b.tabIndex = -1;
  if (c.sub) node(b, 'span', c.sub, 'sub');
  splitBar(b, c.options, {faded: c.faded});
  const words = node(b, 'span', null, 'words');
  node(words, 'span', c.status.short, 'word');
  if (c.world_badge) node(words, 'span', c.world_badge.label, 'wbadge');
  hint(b, c.status.label + '\n' + c.status.tip + (c.world_badge ? '\n' + c.world_badge.tip : ''));
  b.onclick = () => select(c.id, true);
  return b;
}

function drawGrid() {
  const wrap = $('grid');
  wrap.replaceChildren();
  const grid = node(wrap, 'div', null, 'grid');
  grid.setAttribute('role', 'group');
  grid.setAttribute('aria-label', 'Menus by decision point and agent type. Use the arrow keys to move.');
  grid.style.setProperty('--cols', model.families.length);
  node(grid, 'div', null, 'corner');
  for (const f of model.families) hint(node(grid, 'div', f.label, 'fam'), f.tip);
  model.rows.forEach((row, r) => {
    const label = hint(node(grid, 'div', null, 'rowlabel'), row.label + '\n' + row.tip);
    node(label, 'span', row.dp, 'dp');
    if (row.task) node(label, 'span', row.task, 'task');
    model.families.forEach((f, j) => {
      const cell = node(grid, 'div', null, 'cell');
      node(cell, 'span', f.label, 'fam-inline');
      const cards = model.cards.filter(c => c.row === row.key && c.family === f.key);
      if (!cards.length) { node(cell, 'span', '—', 'none'); return; }
      if (cards.length > 1) cell.classList.add('siblings');
      for (const c of cards) cellButton(cell, c, r, j);
    });
  });
  grid.addEventListener('keydown', move);
}

function move(e) {
  const steps = {ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0]};
  if (!steps[e.key] && e.key !== 'Home' && e.key !== 'End') return;
  const buttons = [...$('grid').querySelectorAll('.cell-btn')];
  const here = buttons.indexOf(document.activeElement);
  if (here < 0) return;
  e.preventDefault();
  let next;
  if (e.key === 'Home') next = buttons[0];
  else if (e.key === 'End') next = buttons.at(-1);
  else {
    const [dr, df] = steps[e.key];
    const r = +buttons[here].dataset.r, f = +buttons[here].dataset.f;
    if (dr === 0) next = df > 0 ? buttons[here + 1] : buttons[here - 1];
    else {
      for (let k = r + dr; k >= 0 && k < model.rows.length && !next; k += dr) {
        next = buttons.find(b => +b.dataset.r === k && +b.dataset.f === f);
      }
    }
  }
  if (next) select(next.dataset.card, true, true);
}

function drawHead(c) {
  const host = $('menu-head');
  host.replaceChildren();
  const head = node(host, 'div', null, 'menu-title');
  const h = hint(node(head, 'h2', c.title.text), [c.title.task_tip, c.title.family_tip, c.title.ids].filter(Boolean).join('\n'));
  h.id = 'menu-title';
  node(head, 'span', c.title.count, 'muted');
  splitBar(host, c.options, {faded: c.faded});
  legend(host, c.options);
}

function leafRows(host, leaves, options) {
  const table = node(host, 'div', null, 'leaves');
  table.setAttribute('role', 'table');
  const head = node(table, 'div', null, 'lrow lhead');
  head.setAttribute('role', 'row');
  node(head, 'span', 'Agents who…').setAttribute('role', 'columnheader');
  node(head, 'span', 'Choices').setAttribute('role', 'columnheader');
  node(head, 'span', 'n', 'num').setAttribute('role', 'columnheader');
  leaves.rows.forEach((row, i) => {
    const tr = node(table, 'div', null, 'lrow' + (i === leaves.featured ? ' featured' : ''));
    tr.setAttribute('role', 'row');
    node(tr, 'span', row.text, 'ltext').setAttribute('role', 'cell');
    const cell = node(tr, 'span', null, 'lsplit');
    cell.setAttribute('role', 'cell');
    const opts = options.map((o, k) => ({...o, count: row.counts[k]}));
    splitBar(cell, opts, {label: opts.map(o => o.label + ' ' + o.count).join(', ')});
    node(cell, 'span', row.counts.join(' · '), 'lcounts');
    hint(tr, opts.map(o => o.label + ': ' + o.count + ' of ' + row.n).join('\n'));
    node(tr, 'span', String(row.n), 'num').setAttribute('role', 'cell');
  });
}

function checkList(host, rule, c) {
  const list = node(host, 'ul', null, 'clist');
  list.setAttribute('aria-label', rule.name + ' checks');
  for (const k of rule.checks) {
    const li = node(list, 'li', null, 'crow g-' + k.status + (k.deciding ? ' deciding' : ''));
    node(li, 'b', k.glyph, 'glyph').setAttribute('aria-hidden', 'true');
    hint(node(li, 'span', k.label, 'clabel'), k.tip + (k.deciding ? '\nThis check sets the verdict.' : ''));
    node(li, 'span', k.text, 'cvalue');
    const hist = k.test && c.stats?.shuffles.find(t => t.id === k.test && t.hist);
    if (hist) {
      li.classList.add('linked');
      li.tabIndex = 0;
      li.setAttribute('role', 'button');
      li.setAttribute('aria-label', k.label + ': ' + k.text + '. Show its shuffle test.');
      const open = () => showShuffle(c, k.test);
      li.onclick = open;
      li.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } };
    }
  }
}

function ruleCard(host, rule, c) {
  const box = node(host, 'article', null, 'rcard r-' + rule.status);
  const head = node(box, 'div', null, 'rhead');
  hint(node(head, 'span', rule.name, 'rname'), rule.tip);
  node(head, 'span', rule.source, 'rsrc');
  const status = node(head, 'span', rule.status_label, 'rstatus');
  if (rule.status === 'tentative') hint(status, 'Tentative means the rule met some of the evidence checks. Open the rule to see which checks passed.');
  if (rule.world_badge) hint(node(head, 'span', rule.world_badge.label, 'rstatus'), rule.world_badge.tip);
  if (rule.status === 'none') { node(box, 'p', rule.text, 'rnone'); return; }
  if (rule.sentence) node(box, 'p', rule.sentence, 'sentence');
  if (rule.leaves) leafRows(box, rule.leaves, c.options);
  if (rule.checks?.length) {
    node(box, 'p', 'Is it real?', 'mini-label');
    checkList(box, rule, c);
  }
  node(box, 'p', rule.verdict, 'verdict');
}

function partHead(host, title, sub, tip) {
  const head = node(host, 'div', null, 'phead');
  node(head, 'h3', title, 'ptitle');
  if (sub) hint(node(head, 'span', sub, 'muted'), tip);
  return head;
}

function statusLine(host, item, text) {
  const line = hint(node(host, 'div', null, 'crow g-' + item.status), item.tip);
  node(line, 'b', item.glyph, 'glyph').setAttribute('aria-hidden', 'true');
  node(line, 'span', item.label, 'clabel');
  node(line, 'span', text, 'cvalue');
  return line;
}

// Parallel worlds, part 1: the same citizens in each world, and who switched between them.
function worldsPart(host, c) {
  const w = c.worlds;
  const part = node(host, 'section', null, 'wpart');
  partHead(part, 'Did choices differ across worlds?', w.summary, w.tip);
  if (w.identity_text) node(part, 'p', w.identity_text, 'muted');
  if (w.selection_badge) hint(node(part, 'span', w.selection_badge.label, 'rstatus'), w.selection_badge.tip);
  const rows = node(part, 'div', null, 'wrows');
  for (const r of w.rows) {
    const row = hint(node(rows, 'div', null, 'wrow' + (r.control ? ' control' : '')), r.tip);
    node(row, 'span', r.world, 'wname');
    const cell = node(row, 'span', null, 'lsplit');
    splitBar(cell, r.counts);
    node(cell, 'span', r.counts.map(o => o.count).join(' · '), 'lcounts');
    node(row, 'span', r.text, 'num');
  }
  if (w.pairs.length) {
    node(part, 'p', 'Switches between worlds', 'mini-label');
    const list = node(part, 'ul', null, 'wpairs');
    for (const p of w.pairs) {
      const li = hint(node(list, 'li', null, 'wpair'), p.tip);
      node(li, 'span', p.label, 'wname');
      node(li, 'span', p.text, 'cvalue');
      const moves = node(li, 'span', null, 'wmoves');
      for (const m of p.moves) {
        const k = node(moves, 'span', null, 'key');
        node(k, 'i').style.background = m.color;
        node(k, 'span', m.text);
      }
    }
  }
  node(part, 'p', 'Citizens per choice', 'mini-label');
  const keys = node(part, 'div', null, 'keys');
  for (const o of w.persons) {
    const k = hint(node(keys, 'span', null, 'key'), o.label);
    node(k, 'i').style.background = o.color;
    node(k, 'span', o.short);
    node(k, 'b', o.text);
  }
  if (w.test) statusLine(node(part, 'div', null, 'clist wtest'), w.test, w.test.text);
  if (w.reach_test) statusLine(node(part, 'div', null, 'clist wtest'), w.reach_test, w.reach_test.text);
}

// Parallel worlds, part 2: which information predicted each citizen's own choice.
function predictPart(host, c) {
  const p = c.predict;
  const part = node(host, 'section', null, 'wpart');
  partHead(part, 'What helped predict individual choices?');
  const list = node(part, 'div', null, 'clist');
  for (const r of p.rows) {
    const line = statusLine(list, r, r.verdict);
    line.classList.add('prow');
    node(line, 'span', [r.errors, r.text].filter(Boolean).join(' · '), 'pvalue');
  }
  if (p.cues.length) {
    hint(node(part, 'p', p.cue_head.label, 'mini-label'), p.cue_head.tip);
    const table = node(part, 'div', null, 'cues');
    table.style.setProperty('--worlds', p.worlds.length);
    table.setAttribute('role', 'table');
    const head = node(table, 'div', null, 'cue chead');
    head.setAttribute('role', 'row');
    node(head, 'span', 'Item').setAttribute('role', 'columnheader');
    for (const w of p.worlds) hint(node(head, 'span', w, 'num'), p.cue_head.tip).setAttribute('role', 'columnheader');
    for (const cue of p.cues) {
      const row = node(table, 'div', null, 'cue');
      row.setAttribute('role', 'row');
      hint(node(row, 'span', cue.item, 'ltext'), cue.tip).setAttribute('role', 'cell');
      for (const cell of cue.cells) {
        const td = hint(node(row, 'span', null, 'lsplit'), cell.tip);
        td.setAttribute('role', 'cell');
        splitBar(td, cell.counts);
        node(td, 'span', cell.text, 'lcounts');
      }
    }
  }
}

function drawRules(c) {
  const host = $('rules');
  host.replaceChildren();
  if (c.worlds) worldsPart(host, c);
  if (c.predict) predictPart(host, c);
  if (c.rules) { for (const r of c.rules) ruleCard(host, r, c); return; }
  const box = node(host, 'article', null, 'rcard r-none');
  node(box, 'p', c.rule.text, 'rnone');
}

function drawEvidence(c, force) {
  const host = $('evidence');
  if (!force && host.dataset.card === c.id && Math.abs(host.clientWidth - drawnWidth) < 4) return;
  host.dataset.card = c.id;
  drawnWidth = host.clientWidth;
  side($('comparisons'), c);
  evidence(host, c);
}

// Keep selection inside the bounded selector without moving the page or iframe.
function revealCohort(button) {
  const viewport = $('grid'), rect = viewport.getBoundingClientRect();
  const header = viewport.querySelector('.fam');
  const top = rect.top + (header ? header.getBoundingClientRect().height : 0) + 5;
  const bottom = rect.top + viewport.clientHeight - 3;
  const selectedRect = button.getBoundingClientRect();
  if (selectedRect.top < top) viewport.scrollTop += selectedRect.top - top;
  else if (selectedRect.bottom > bottom) viewport.scrollTop += selectedRect.bottom - bottom;
}

function select(id, user, focus) {
  const c = card(id) ?? model.cards[0];
  if (model.identity && user && id !== model.selected) {
    send('setComponentValue', {dataType: 'json', value: {
      action: 'select', identity: model.identity, id, nonce: crypto.randomUUID()
    }});
    $('announce').textContent = 'Opening ' + c.title.text;
    return;
  }
  selected = c.id;
  remember(selected);
  for (const b of $('grid').querySelectorAll('.cell-btn')) {
    const on = b.dataset.card === selected;
    b.classList.toggle('on', on);
    b.setAttribute('aria-pressed', String(on));
    b.tabIndex = on ? 0 : -1;
    if (on) {
      if (focus) b.focus({preventScroll: true});
      revealCohort(b);
    }
  }
  drawHead(c);
  drawRules(c);
  $('side').hidden = $('evidence').hidden = !c.stats;
  drawEvidence(c, true);
  if (user) $('announce').textContent = 'Selected ' + c.title.text + ': ' + c.status.label + '.';
}

function render() {
  $('export').textContent = 'Export functions (' + model.export.count + ')';
  $('export').disabled = !model.export.count;
  hint($('export-wrap'), model.export.tip);
  const restore = model.identity && $('grid').contains(document.activeElement);
  drawGrid();
  const keep = model.identity ? model.selected : [selected, recall(), model.selected].find(id => id && card(id));
  select(keep ?? model.cards[0].id, false, restore);
}

$('export').onclick = () => {
  request = crypto.randomUUID();
  send('setComponentValue', {dataType: 'json', value: {action: 'export', run_id: model.run_id, identity: model.identity, nonce: request}});
};
let resizeTimer;
new ResizeObserver(() => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (model && selected) drawEvidence(card(selected), false); }, 120);
}).observe($('evidence'));

window.addEventListener('message', ({source, data}) => {
  if (source !== parent || data?.type !== 'streamlit:render') return;
  const args = data.args, prev = model;
  model = args.model;
  if (!model?.cards?.length) return;
  const next = JSON.stringify(model);
  if (next !== revision) {
    revision = next;
    if (prev?.run_id !== model.run_id) selected = null;
    render();
  }
  if (args.download && args.download.nonce === request) {
    request = null;
    const url = URL.createObjectURL(new Blob([args.download.text], {type: 'application/json'}));
    const link = node(document.body, 'a');
    link.href = url; link.download = args.download.name; link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
});
setupTips();
new ResizeObserver(() => send('setFrameHeight', {height: Math.ceil($('view').getBoundingClientRect().height) + 2})).observe($('view'));
send('componentReady', {apiVersion: 1});
