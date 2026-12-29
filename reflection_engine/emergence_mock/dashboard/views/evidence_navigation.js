// Delegation survives Streamlit replacing the sanitised reader on fragment reruns.
(() => {
  const key = Symbol.for('reflection.evidenceNavigation');
  window[key]?.abort();
  const controller = window[key] = new AbortController();
  const options = {signal: controller.signal};
  const frame = () => document.querySelector('iframe[src*="flow_component"]');
  const moveTo = element => {
    element.focus({preventScroll: true});
    element.scrollIntoView({block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'});
  };
  function reset(reader) {
    reader.querySelectorAll('.ep-current').forEach(el => el.classList.remove('ep-current'));
    reader.querySelectorAll('.ep-return').forEach(el => el.hidden = true);
    reader.querySelectorAll('.ep-outside.ep-path').forEach(el => {
      el.hidden = true;
      el.classList.remove('ep-path');
    });
    reader.querySelector('.ep-reveal').hidden = true;
  }
  function jump(reader, id, origin) {
    const record = [...reader.querySelectorAll('[data-observation-id]')].find(el => el.dataset.observationId === id);
    if (!record) return;
    reset(reader);
    const reveal = reader.querySelector('.ep-reveal');
    function open() {
      reveal.hidden = true;
      record.hidden = false;
      record.classList.add('ep-path', 'ep-current');
      record.open = true;
      const back = record.querySelector('.ep-return');
      back.textContent = origin ? '↑ Back to table' : '↑ Back to graph';
      back.hidden = false;
      back.onclick = () => {
        reset(reader);
        if (origin) moveTo(origin);
        else {
          const graph = frame();
          if (graph) moveTo(graph.contentDocument?.querySelector('[data-ep-read]') || graph);
        }
      };
      moveTo(record.querySelector('summary'));
    }
    if (origin) origin.closest('tr').classList.add('ep-current');
    if (!record.hidden) return open();
    reveal.hidden = false;
    const button = reveal.querySelector('button');
    button.onclick = open;
    moveTo(button);
  }
  document.addEventListener('click', event => {
    const button = event.target.closest('.ep-reader button');
    if (!button) return;
    const reader = button.closest('.ep-reader');
    if (button.hasAttribute('data-answer')) jump(reader, button.dataset.answer, button);
    if (button.hasAttribute('data-flag')) {
      const graph = frame();
      if (!graph) return;
      graph.contentWindow.postMessage({type: 'ep-focus-flag', scope: reader.dataset.scope, key: button.dataset.flag}, location.origin);
      moveTo(graph);
    }
  }, options);
  window.addEventListener('message', event => {
    const data = event.data;
    if (data?.type !== 'ep-read-answer' || event.source !== frame()?.contentWindow) return;
    // A quick click can reach the host before the zoom's Python rerun. Wait
    // for that exact selection instead of opening a row about to be replaced.
    const id = String(data.observationId);
    const pending = Symbol.for('reflection.pendingRead');
    window[pending]?.disconnect();
    function ready() {
      const reader = document.querySelector('.ep-reader');
      if (!reader || reader.dataset.scope !== data.scope) return true;
      const read = frame()?.contentDocument?.querySelector('[data-ep-read]');
      if (!read?.getClientRects().length || read.closest('[inert]') || read.dataset.epRead !== id) return true;
      if (reader.dataset.individual !== id) return false;
      jump(reader, id, null);
      return true;
    }
    if (ready()) return;
    const observer = window[pending] = new MutationObserver(() => {
      if (ready()) observer.disconnect();
    });
    observer.observe(document.body, {childList: true, subtree: true});
    setTimeout(() => observer.disconnect(), 5000);
  }, options);
})();
