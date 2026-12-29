// Preserve the open menu, keyboard position and unsent edits across Streamlit renders.
export default function ({parentElement, data:[data], setTriggerValue}) {
  const root = parentElement.querySelector('.f45');
  if (root.toolbar?.scope === data.scope) {
    root.toolbar.receive(data, setTriggerValue);
    return root.toolbar.cleanup;
  }
  root.toolbar?.destroy();
  root.replaceChildren();
  const {scope, stages, labels, pageSize} = data;
  const selected = structuredClone(data.selected);
  const population = [
    ['phase','Phase','All'], ['task','Task','All'],
    ['contacted','Contacted','Any','Contacted before deciding'],
    ['agent_token','Agents','All']
  ];
  const fields = data.populationOnly ? population : [
    ['context','Group by','None','Group by context'],
    ['themes','Themes','Any','Themes present'],
    ...population,
    ['evidence','Evidence','None','Evidence criteria']
  ];
  function el(parent, tag, cls='', text='') {
    const node = document.createElement(tag);
    node.className = cls;
    node.textContent = text;
    parent.append(node);
    return node;
  }
  const track = el(root,'div',data.populationOnly ? 'track short' : 'track');
  const step = el(root,'button','step','›');
  const pop = el(root,'div','f45pop');
  pop.popover = 'manual';
  let owner, menu=false, timer, searchTimer, request, receivePage, cleanupTimer;
  let seq = data.seq, send = setTriggerValue, requestId = 0;
  const events = new AbortController();
  const opts = {signal:events.signal, capture:true};
  function cue() {
    const max = track.scrollWidth - track.clientWidth;
    step.style.display = max > 1 ? 'flex' : 'none';
    const back = track.scrollLeft >= max-2;
    step.textContent = back ? '‹' : '›';
    step.setAttribute('aria-label', back ? 'First filters' : 'Next filters');
    step.onclick = () => track.scrollTo({left:back ? 0 : track.scrollLeft+track.clientWidth*.75});
  }
  const observer = new ResizeObserver(cue);
  observer.observe(track);
  track.onscroll = cue;
  function flush() {
    if (!timer) return;
    clearTimeout(timer);
    timer = null;
    send('edit', {scope, seq:++seq, values:structuredClone(selected)});
  }
  function changed() {
    clearTimeout(timer);
    timer = setTimeout(flush, 300);
  }
  function browse(params, callback) {
    request = ++requestId;
    receivePage = callback;
    send('browse',{scope, id:request, ...params});
  }
  function destroy() {
    clearTimeout(timer);
    clearTimeout(searchTimer);
    events.abort();
    observer.disconnect();
    pop.remove();
    delete root.toolbar;
  }
  root.toolbar = {
    scope, destroy,
    cleanup() { cleanupTimer = setTimeout(destroy, 0); },
    receive(next, trigger) {
      clearTimeout(cleanupTimer);
      send = trigger;
      if (next.page && next.page.id === request) {
        request = null;
        receivePage(next.page);
      }
      if (owner) requestAnimationFrame(place);
    }
  };
  function close(restore=false, commit=true) {
    if (commit) flush();
    clearTimeout(searchTimer);
    request = null;
    pop.hidePopover();
    menu = false;
    owner?.setAttribute('aria-expanded','false');
    if (restore) owner?.focus({preventScroll:true});
    pop.hidePopover();
    owner = null;
  }
  function place() {
    if (!owner) return;
    const rect = owner.getBoundingClientRect();
    const above = innerHeight-rect.bottom < 300 && rect.top > innerHeight-rect.bottom;
    pop.style.maxHeight = Math.max(100,(above ? rect.top : innerHeight-rect.bottom)-18)+'px';
    pop.style.left = Math.max(12,Math.min(innerWidth-pop.offsetWidth-12,rect.left))+'px';
    pop.style.top = (above ? rect.top-pop.offsetHeight-6 : rect.bottom+6)+'px';
  }
  // Moving straight to another field is one continuous edit, including via Tab.
  const outside = e => {
    if (!pop.contains(e.target) && !owner?.contains(e.target)) close(false,!track.contains(e.target));
  };
  document.addEventListener('pointerdown',outside,opts);
  document.addEventListener('focusin',outside,opts);
  document.addEventListener('keydown',e=>{
    if (owner && e.key==='Escape') { e.preventDefault(); close(true); }
  },opts);
  window.addEventListener('resize',place,opts);
  document.addEventListener('scroll',place,opts);
  const nameOf = id => Object.hasOwn(labels,id) ? labels[id] : id;
  const criterion = ([stage,source,item]) => [stages[stage],source,item ? nameOf(item) : 'Any item'].join(' · ');

  // Query only the active field. Filtering and paging never submit analysis jobs.
  function picker(parent, field, label, onPick, {stage,source,values,chosen}={}) {
    const search = el(parent,'input');
    search.type = 'search';
    search.placeholder = 'Search '+label.toLowerCase();
    search.setAttribute('aria-label',search.placeholder);
    search.maxLength = 500;
    const list = el(parent,'div','choices');
    const nav = el(parent,'div','paging');
    let selectedOnly = false;
    const selectedButton = values && el(parent,'button','reset');
    function updateButton() {
      if (!values) return;
      selectedButton.textContent = selectedOnly ? 'Show all options' : 'Show selected ('+values.length+')';
      selectedButton.hidden = !values.length && !selectedOnly;
    }
    function draw({rows,more,offset}) {
      list.replaceChildren();
      list.scrollTop = 0;
      nav.replaceChildren();
      if (!rows.length) el(list,'div','value','No matches');
      for (const [id,label] of rows) {
        const row = el(list,'label','choice');
        const box = el(row,'input');
        box.type = values ? 'checkbox' : 'radio';
        box.checked = values ? values.includes(id) : id===chosen;
        el(row,'span','',label);
        box.onchange = () => {
          labels[id] = label;
          if (!values) {
            chosen = id;
            for (const other of list.querySelectorAll('input')) other.checked = other===box;
          }
          onPick(id,box.checked);
          updateButton();
          if (selectedOnly) {
            const index = Array.from(list.children).indexOf(row);
            load(offset && rows.length===1 ? offset-pageSize : offset);
            const remaining = list.querySelectorAll('input');
            (remaining[Math.min(index,remaining.length-1)] || search).focus({preventScroll:true});
          }
          place();
        };
      }
      if (more || offset) {
        const prev = el(nav,'button','','←');
        prev.setAttribute('aria-label','Previous options');
        prev.disabled = !offset;
        prev.onclick = () => load(offset-pageSize);
        el(nav,'span','', (offset+1)+'–'+(offset+rows.length));
        const next = el(nav,'button','','→');
        next.setAttribute('aria-label','Next options');
        next.disabled = !more;
        next.onclick = () => load(offset+pageSize);
      }
      place();
    }
    function load(offset) {
      clearTimeout(searchTimer);
      const term = search.value;
      if (selectedOnly) {
        request = null;
        const filtered = values.filter(id=>nameOf(id).toLowerCase().includes(term.toLowerCase()));
        draw({rows:filtered.slice(offset,offset+pageSize).map(id=>[id,nameOf(id)]),
              more:filtered.length>offset+pageSize,offset});
      } else {
        list.replaceChildren();
        nav.replaceChildren();
        el(list,'div','value','Loading options…');
        browse({field,stage,source,offset,term},draw);
      }
    }
    if (values) {
      selectedButton.onclick = () => {selectedOnly=!selectedOnly; updateButton(); load(0)};
      updateButton();
    }
    search.oninput = () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(()=>load(0),130);
    };
    load(0);
    return search;
  }

  function evidenceEditor(values, save) {
    const rows = el(pop,'div');
    function renderRows() {
      rows.replaceChildren();
      values.forEach((v,i)=>{
        const row = el(rows,'div','criterion');
        el(row,'span','',criterion(v));
        const remove = el(row,'button','','×');
        remove.setAttribute('aria-label','Remove '+criterion(v));
        remove.onclick = () => {values.splice(i,1); save(); renderRows(); stage.focus(); place()};
      });
    }
    renderRows();
    function select(title, placeholder) {
      const label = el(pop,'label');
      el(label,'span','label',title);
      const select = el(label,'select');
      select.add(new Option(placeholder,''));
      return select;
    }
    const stage = select('Stage','Choose a stage');
    for (const id of ['framing','narrowing','decision']) {
      if (stages[id]) stage.add(new Option(stages[id],id));
    }
    const source = select('Source','Choose a source');
    const item = el(pop,'div');
    const add = el(pop,'button','add','Add criterion');
    let itemId = null;
    source.disabled = add.disabled = true;
    function resetItem() {
      clearTimeout(searchTimer);
      request = null;
      itemId = null;
      item.replaceChildren();
      add.disabled = !source.value;
      if (!source.value) return;
      el(item,'span','label','Item cited');
      const any = el(item,'button','any','Any item');
      any.setAttribute('aria-label','Item cited, Any item');
      const choices = el(item,'div');
      any.onclick = () => {
        if (choices.childElementCount) {
          resetItem();
          place();
          return;
        }
        any.textContent = 'Use any item';
        any.setAttribute('aria-label','Use any item');
        picker(choices,'item','Items',id=>{
          itemId = id;
          choices.replaceChildren();
          any.textContent = nameOf(id);
          any.setAttribute('aria-label','Item cited, '+nameOf(id));
          add.focus();
        },{stage:stage.value,source:source.value,chosen:itemId}).focus();
        place();
      };
    }
    stage.onchange = () => {
      source.length = 1;
      source.disabled = true;
      resetItem();
      if (!stage.value) return;
      function sources(offset) {
        browse({field:'source',stage:stage.value,offset},page=>{
          for (const [id,label] of page.rows) source.add(new Option(label,id));
          if (page.more) sources(offset+pageSize);
          else source.disabled = false;
        });
      }
      sources(0);
    };
    source.onchange = () => {resetItem(); place()};
    add.onclick = () => {
      const value = [stage.value,source.value,itemId];
      if (!values.some(v=>JSON.stringify(v)===JSON.stringify(value))) {
        values.push(value);
        save();
        renderRows();
      }
      stage.value = '';
      stage.onchange();
      stage.focus();
      place();
    };
    return stage;
  }

  for (const [key,label,empty,full=label] of fields) {
    const field = el(track,'div','field');
    el(field,'span','label',label);
    const button = el(field,'button'), summary = el(button,'span');
    const values = selected[key] ??= [];
    const evidence = key==='evidence';
    const details = () => values.map(evidence ? criterion : nameOf);
    const describe = () => values.length>8 ? values.length+' selected' : values.length ? details().join('\n') : empty;
    function paint() {
      summary.textContent = !values.length ? empty : values.length===1 ? details()[0] :
        values.length+(evidence ? ' criteria' : ' selected');
      button.classList.toggle('active',values.length>0);
      button.setAttribute('aria-label',full+', '+describe());
    }
    button.setAttribute('aria-expanded','false');
    button.setAttribute('aria-haspopup','dialog');
    paint();
    function show(open) {
      if (menu && !open) return;
      owner = button;
      menu = open;
      pop.replaceChildren();
      pop.className = open ? 'f45pop' : 'f45pop tip';
      pop.setAttribute('role',open ? 'dialog' : 'tooltip');
      pop.setAttribute('aria-label',full);
      el(pop,'strong','',full);
      const detail = !evidence || !open ? el(pop,'div','value',describe()) : null;
      function save() {
        paint();
        if (detail) detail.textContent = describe();
        changed();
      }
      let focus;
      if (open) {
        button.setAttribute('aria-expanded','true');
        if (evidence) focus = evidenceEditor(values,save);
        else {
          focus = picker(pop,key,label,(id,checked)=>{
            if (checked) values.push(id);
            else values.splice(values.indexOf(id),1);
            save();
          },{values});
          el(pop,'button','reset','Restore default').onclick = () => {values.length=0; save(); close(true)};
        }
      }
      pop.showPopover();
      place();
      focus?.focus({preventScroll:true});
    }
    button.onpointerenter = e => {if (e.pointerType==='mouse') show(false)};
    button.onpointerleave = () => {if (!menu && owner===button && !button.matches(':focus-visible')) close(false,false)};
    button.onfocus = () => {
      field.scrollIntoView({inline:'nearest',block:'nearest'});
      if (button.matches(':focus-visible')) show(false);
    };
    button.onclick = () => menu && owner===button ? close(true) : show(true);
  }
  cue();
  return root.toolbar.cleanup;
}
