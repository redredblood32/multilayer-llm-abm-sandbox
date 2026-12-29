// Small DOM helpers shared by the Decision rules view. No values are chosen or parsed here.
export function node(parent, tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  parent.append(e);
  return e;
}

export function hint(element, text) {
  if (!text) return element;
  element.dataset.tip = text;
  element.setAttribute('aria-description', text);
  const focusable = ['BUTTON', 'SUMMARY', 'A'].includes(element.tagName);
  if (!focusable && !element.hasAttribute('tabindex')) element.setAttribute('tabindex', '0');
  return element;
}

export function setupTips() {
  const tip = document.getElementById('tip');
  function show(e) {
    const target = e.target.closest?.('[data-tip]');
    if (!target) { tip.hidden = true; return; }
    tip.textContent = target.dataset.tip;
    tip.hidden = false;
    const rect = target.getBoundingClientRect();
    const x = e.type === 'focusin' ? rect.left : e.clientX;
    const y = e.type === 'focusin' ? rect.bottom : e.clientY;
    tip.style.left = Math.max(2, Math.min(x + 10, innerWidth - tip.offsetWidth - 3)) + 'px';
    tip.style.top = Math.max(2, Math.min(y + 12, innerHeight - tip.offsetHeight - 3)) + 'px';
  }
  document.addEventListener('pointermove', show);
  document.addEventListener('focusin', show);
  for (const event of ['pointerleave', 'focusout', 'click', 'keydown']) document.addEventListener(event, () => { tip.hidden = true; });
}

// A row of segments in the observed split, in offered order. Counts, not percentages.
export function splitBar(host, options, {faded = false, label} = {}) {
  const bar = node(host, 'div', null, 'split' + (faded ? ' faded' : ''));
  bar.setAttribute('role', 'img');
  bar.setAttribute('aria-label', label ?? options.map(o => o.label + ' ' + o.count).join(', '));
  const total = options.reduce((n, o) => n + o.count, 0);
  if (!total) node(bar, 'span', null, 'empty');
  for (const o of options) {
    if (!o.count) continue;
    const seg = node(bar, 'span');
    seg.style.flex = o.count + ' 1 0';
    seg.style.background = o.color;
  }
  return bar;
}

export function legend(host, options) {
  const keys = node(host, 'div', null, 'keys');
  for (const o of options) {
    const k = hint(node(keys, 'span', null, 'key'), o.label + ': ' + o.count);
    node(k, 'i').style.background = o.color;
    node(k, 'span', o.short);
    node(k, 'b', String(o.count));
  }
  return keys;
}
