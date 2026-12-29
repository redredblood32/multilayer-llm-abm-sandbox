'use strict';

// A direct pick is a final filter on the current route. Its siblings are
// observations, not agent tokens (one agent can submit several responses).
function inspectAnswer(p, index) {
  if (isCompare() || focusFor(p)) return;
  const id = p.views[view].strands.answers[index]?.id;
  if (id == null || zoom.at(-1)?.observation === id) return;
  finishAnimation(false);
  if (tableMode) {
    tableMode=false;
    for (const b of $('presentation').querySelectorAll('button')) b.setAttribute('aria-pressed',String(b.dataset.value==='diagram'));
  }
  if (zoom.at(-1)?.observation != null) zoom.pop();
  zoom.push({observation:id});
  clearHover();
  notice = '';
  render(800, {direction:'in', member:index});
}

function sendFlag(key) {
  if (isCompare()) return;
  finishAnimation(false);
  clearHover();
  send('setComponentValue', {dataType:'json', value:{
    id:models()[0].id, scope:root.scope, view, zoom, ...preparedIndices(models()[0]), flag:key, nonce:++flagNonce, seq:++eventSequence
  }});
}

function answerControls(p, m) {
  const picker = $('inspect'), n = m.answers.length;
  $('answer-controls').hidden = isCompare() || !n;
  $('legend').hidden = !isCompare() && n===1 && !tableMode;
  if (isCompare() || !n) return;
  $('answer-count').textContent = n === 1 ? 'Individual response' : n+' answers';
  if (p.frame) {
    picker.hidden = !p.individual;
    picker.disabled = true;
    picker.replaceChildren(new Option(p.individual?.name||'',''));
    return;
  }
  const strands = p.views[view].strands;
  const direct = zoom.at(-1)?.observation != null && !focusFor(p);
  const choices = direct ? FlowZoom.compute(p,view,FlowZoom.constraints(zoom.slice(0,-1))).answers : m.answers;
  const label = i => strands.labels[strands.answers[i].agent] || strands.answers[i].agent;
  const counts = new Map(), seen = new Map();
  for (const i of choices) counts.set(label(i),(counts.get(label(i))||0)+1);
  const options = [...choices].sort((a,b)=>label(a).localeCompare(label(b),undefined,{numeric:true})).map(i=>{
    const name = label(i);
    seen.set(name,(seen.get(name)||0)+1);
    return new Option(name + (counts.get(name)>1?' · answer '+seen.get(name):''),String(i));
  });
  if (n>1) options.unshift(new Option('Inspect an agent',''));
  picker.replaceChildren(...options);
  picker.value = n===1 ? String(m.answers[0]) : '';
  picker.disabled = choices.length===1 || !!focusFor(p);
  picker.hidden = !!focusFor(p) && n>1;
  picker.title = n===1 ? label(m.answers[0]) : 'Inspect an agent';
  picker.onchange = () => { if (picker.value!=='') inspectAnswer(p,Number(picker.value)); };
  if (!attribute && colour==='outcome') {
    const counts = new Map();
    for (const i of m.answers) {
      const key = strands.answers[i].outcome;
      counts.set(key,(counts.get(key)||0)+1);
    }
    const keys = p.outcomes.filter(k=>k.key!=='__open__');
    [...$('legend').children].forEach((item,i)=>item.append(document.createTextNode(' · '+(counts.get(keys[i].key)||0))));
  }
}

function responseContent(box,p,i) {
  const source=p.views.source||p.views.theme, strands=source.strands;
  const individual=p.individual;
  const record = individual ? {id:individual.observation_id,outcome:individual.outcome,cols:individual.stages} : strands.answers[i];
  const outcome = p.outcomes.find(o=>o.key===record.outcome);
  const result = el('div','response-outcome');
  result.append(el('small',null,'Outcome'),el('strong',null,outcome?.label||record.outcome));
  box.style.setProperty('--outcome',outcome?.colour||'#8e939b');
  const stages = el('ol','response-stages');
  record.cols.forEach((col,c)=>{
    const item = el('li');
    const sources = new Set(individual?col:col.map(([pi])=>strands.paths[pi][p.views.source?0:1]));
    item.append(el('small',null,source.columns[c].title),
                el('strong',null,[...sources].map(k=>strands?.labels[k]||k).join(' + ')||'No step recorded'));
    for (const excerpt of individual?.excerpts[c]||p.excerpts?.[record.id]?.[c]||[]) {
      if (excerpt) item.append(el('p',null,excerpt));
    }
    stages.append(item);
  });
  const read = el('button','read-response','Read full response ↓');
  read.dataset.epRead = String(record.id);
  read.onclick = () => {
    finishAnimation();
    parent.postMessage({type:'ep-read-answer',scope:root.scope,id:p.id,observationId:record.id},'*');
  };
  box.replaceChildren(result,stages,read);
}

function sourceList(box,p,m) {
  box.replaceChildren();
  m.columns.forEach((col,c)=>{
    box.append(el('h3',null,col.title));
    for (const node of col.nodes) {
      const button = el('button','source-choice');
      button.append(el('span',null,node.label),el('b',null,node.answers));
      button.disabled = !!focusFor(p) || same(prefixes()[c],node.path);
      button.onclick = () => choose(p,c,node.id);
      box.append(button);
    }
  });
}

// Keep the live SVG mounted behind the response. Its weighted paths interpolate
// both ways, even if Back or a resize interrupts the cross-fade.
function presentChart(section,p,m,ms,motion,before) {
  const stage = section.querySelector('.visual');
  const svg = stage.querySelector('svg'), detail = stage.querySelector('.response');
  const list = stage.querySelector('.source-list'), prev = stage.current;
  const single = !isCompare() && m.answers.length===1;
  const narrow = !isCompare() && section.clientWidth<600;
  const next = single ? detail : narrow ? list : svg;
  stage.current = next;
  stage.hidden = tableMode || !m.mass;
  if (single) responseContent(detail,p,m.answers[0]);
  if (next===list) sourceList(list,p,m);
  const settle = () => {
    d3.select(stage).interrupt('panel').style('height',null);
    for (const part of [svg,list,detail]) {
      d3.select(part).interrupt('panel').style('opacity',null);
      part.style.display = part===next ? '' : 'none';
      part.inert = part!==next;
    }
    if (next!==detail) detail.replaceChildren();
    if (next!==list) list.replaceChildren();
    height();
  };
  if (!prev || !duration(ms) || stage.hidden || prev===next) {
    settle();
    return null;
  }
  next.style.display = '';
  next.inert = false;
  prev.inert = true;
  const after = next===svg ? section.__geometry.height : next.offsetHeight;
  const delay = motion ? 150 : 0, move = motion ? 500 : ms;
  d3.select(stage).style('height',before+'px').transition('panel').delay(delay).duration(move)
    .ease(d3.easeCubicInOut).style('height',after+'px');
  d3.select(prev).transition('panel').delay(delay).duration(move).style('opacity',0);
  d3.select(next).style('opacity',0).transition('panel').delay(delay).duration(ms-delay).style('opacity',1);
  return settle;
}
