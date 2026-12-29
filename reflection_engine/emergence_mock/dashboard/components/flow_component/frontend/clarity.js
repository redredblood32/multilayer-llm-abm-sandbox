'use strict';
let tableMode = false;
let traceTimer;
const positions = ['opening evidence', 'supporting evidence', 'closing evidence', 'outcome'];

function boxNumber(node, model) {
  const n = model.answers.length;
  if (node.c === 3) return pct(node.answers / n);
  if (view === 'source' && node.c !== 1) return node.answers + ' of ' + n;
  return n < 20 ? 'in ' + node.answers + ' of ' + n : pct(node.w / model.mass);
}
function closingText(p, model, limit = 4) {
  const nodes = [...model.columns[2].nodes].sort((a,b) => b.w-a.w);
  return nodes.slice(0,limit).map(n => n.label+' '+(view==='source'?n.answers+(limit===2?' of '+model.answers.length:''):pct(n.w/model.mass))).join(', ')
    +(nodes.length>limit?', and '+(nodes.length-limit)+' more':'');
}
function hoverBreakdown(p, members, compact=false) {
  const counts = {};
  const attr = p.attributes.find(a=>a.name===attribute);
  for(const i of members) {
    const r = p.views[view].strands.answers[i];
    const key = attribute ? attr.assignments[i]??'__not_recorded__' : colour==='group'?r.group:r.outcome;
    counts[key]=(counts[key]||0)+1;
  }
  return keysFor(p).filter(k=>counts[k.key]).map(k=>counts[k.key]+' '+(compact?k.label.split(',')[0]:k.label)).join(' · ');
}
function traceTip(event, mark, p, model, type) {
  if(animation)return;
  const lookup=(c,id)=>model.columns[c].nodes.find(n=>n.id===id);
  if(p.frame){
    const title=type==='node'?mark.label:lookup(mark.c,mark.a).label+' → '+lookup(mark.c+1,mark.b).label;
    tip(event.clientX?event:event.target.getBoundingClientRect(),title+' · '+mark.answers+' of '+model.answers.length);
    return;
  }
  const terminal=mark.terminal;
  let first;
  if(terminal && mark.members.length===1) {
    const r=p.views[view].strands.answers[mark.members[0]];
    first=((p.views[view].strands.labels||p.detail_labels)[r.agent]||r.agent)+' · '+(p.outcomes.find(o=>o.key===r.outcome)?.label||r.outcome);
    tip(event.target&&!event.clientX?{clientX:event.target.getBoundingClientRect().left,clientY:event.target.getBoundingClientRect().top}:event,first);
    return;
  }
  first=type==='node'?mark.label+' · '+positions[mark.c]:lookup(mark.c,mark.a).label+' → '+lookup(mark.c+1,mark.b).label;
  const shared=type==='node'&&(view==='theme'&&mark.c<3||mark.c===1);
  let second=(shared?'in ':'')+mark.answers+' of '+model.answers.length+' answers';
  if(shared && !attribute && colour!=='group' && model.answers.length>=20)second+=' · '+pct(mark.w/model.mass)+' of '+positions[mark.c];
  else if(!shared || attribute || colour==='group') {
    let parts=hoverBreakdown(p,mark.members);
    const ctx=shorten.canvas?.getContext('2d');
    if(parts.length>48 || ctx?.measureText(second+' · '+parts).width>320)parts=hoverBreakdown(p,mark.members,true);
    if(parts)second+=' · '+parts;
  }
  const e=event.clientX?event:{clientX:event.target.getBoundingClientRect().left,clientY:event.target.getBoundingClientRect().top};
  tip(e,first+'\n'+second);
}
function startTrace(event, mark, p, model, type) {
  if(animation)return;
  clearTimeout(traceTimer);
  traceTip(event,mark,p,model,type);
  if(p.frame)return;
  traceTimer=setTimeout(()=>{
    if(animation)return;
    hover={type,c:mark.c,node:mark.id,a:mark.a,b:mark.b,p:p.id,members:mark.members};
    highlight();
  },80);
}
function flagEntries(p) {
  return [...(args?.flags?.[p.id]||[])].sort((a,b)=>Number(b.recurring)-Number(a.recurring)||a.column-b.column||a.key.localeCompare(b.key));
}
function flagPath(geometry,offset,weight,ratio) {
  const y1=geometry.sy+(offset+weight/2)*ratio,y2=geometry.ty+(offset+weight/2)*ratio,mid=(geometry.x1+geometry.x2)/2;
  return `M${geometry.x1},${y1}C${mid},${y1} ${mid},${y2} ${geometry.x2},${y2}`;
}
function flagGeometry(p,g) {
  const lines=[],diamonds=[],entries=flagEntries(p),cs=effectivePrefixes(p);
  entries.forEach((flag,order)=>{
    const trace=FlowZoom.compute(p,view,cs,attribute,flag.members);
    for(const link of g.links) {
      const row=trace.links[link.c].find(r=>r.a===link.a&&r.b===link.b);
      if(!row?.w)continue;
      const offset=Math.max(0,(link.w-Math.min(link.w,row.w))/2);
      lines.push({flag,order,key:flag.key+'|'+link.key,d:flagPath(link.geometry,offset,Math.min(link.w,row.w),link.geometry.h/link.w)});
      // Shared observations reuse the same bounded ribbon geometry.
    }
    const anchorShares=new Map();
    for(const node of g.nodes) {
      const share=trace.columns[node.c].nodes.find(n=>n.id===node.id)?.w||0;
      if(!share)continue;
      const key=node.c+'|'+node.id;
      anchorShares.set(key,{share:Math.min(node.w,share),offset:Math.max(0,(node.w-share)/2)});
    }
    if(cs[flag.column])return;
    for(const name of flag.nodes) {
      const node=g.nodes.find(n=>n.c===flag.column&&n.path[0]===name);
      if(!node)continue;
      const portion=anchorShares.get(node.c+'|'+node.id);
      if(portion)diamonds.push({flag,key:flag.key+'|'+name,x:node.x,
                                y:node.y+node.h*(order+.5)/Math.max(1,entries.length)});
    }
  });
  return {lines,diamonds};
}
function flagInteraction(selection) {
  selection.on('pointerenter focus',(e,d)=>{
    flagHover=d.flag.key;hover={type:'flag',p:models()[0].id,members:d.flag.members};
    tip(e.clientX?e:{clientX:e.target.getBoundingClientRect().left,clientY:e.target.getBoundingClientRect().top},d.flag.lines.join('\n'));
    highlight();
  }).on('pointermove',(e,d)=>tip(e,d.flag.lines.join('\n')))
    .on('pointerleave blur',clearHover)
    .on('click',(e,d)=>{e.stopPropagation();sendFlag(d.flag.key);})
    .on('keydown',(e,d)=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();e.stopPropagation();sendFlag(d.flag.key);}});
}
function drawFlags(svg,p,g) {
  const oldLines=svg.select('.flag-lines'),oldDiamonds=svg.select('.flag-diamonds');
  if(p.frame||isCompare()||tableMode||view!=='source'||!flagsOn||focusFor(p)||g.width<600||svg.node().style.display==='none') {oldLines.remove();oldDiamonds.remove();return;}
  const {lines,diamonds}=flagGeometry(p,g),pinned=pinnedFocus?.[p.id]||[];
  const isPinned=f=>pinned.length===f.members.length&&f.members.every(i=>pinned.includes(i));
  const visibleLines=lines.filter(d=>!isPinned(d.flag)&&(d.order<6||flagHover===d.flag.key));
  const visibleDiamonds=diamonds.filter(d=>!isPinned(d.flag));
  const lineGroup=oldLines.empty()?svg.insert('g','.nodes').attr('class','flag-lines'):oldLines;
  const diamondGroup=oldDiamonds.empty()?svg.append('g').attr('class','flag-diamonds'):oldDiamonds;
  const paths=lineGroup.selectAll('g.flag-line').data(visibleLines,d=>d.key).join(enter=>{
    const group=enter.append('g').attr('class','flag-line');
    group.append('path').attr('class','flag-underlay');group.append('path').attr('class','flag-ink');group.append('path').attr('class','flag-hit');
    return group;
  });
  paths.attr('data-flag',d=>d.flag.key).attr('opacity',d=>flagHover===d.flag.key?1:flagHover?.1:.32);
  paths.selectAll('path').attr('d',d=>d.d);
  paths.select('.flag-hit').attr('tabindex',0).attr('role','button').attr('aria-label',d=>d.flag.lines.join('. '));
  flagInteraction(paths.select('.flag-hit'));
  const marks=diamondGroup.selectAll('g.flag-diamond').data(visibleDiamonds,d=>d.key).join(enter=>{
    const group=enter.append('g').attr('class','flag-diamond');group.append('path').attr('class','flag-glyph');group.append('text').attr('class','flag-count');group.append('rect').attr('class','flag-diamond-hit');return group;
  });
  marks.attr('data-flag',d=>d.flag.key).attr('opacity',d=>pinned.length?.5:1);
  marks.select('.flag-glyph').attr('d',d=>`M${d.x},${d.y-3.5}L${d.x+3.5},${d.y} ${d.x},${d.y+3.5} ${d.x-3.5},${d.y}Z`);
  marks.select('.flag-count').attr('x',d=>d.x-7).attr('y',d=>d.y+3.5).attr('text-anchor','end').text(d=>d.flag.members.length>1?d.flag.members.length:'');
  marks.select('.flag-diamond-hit').attr('x',d=>d.x-6).attr('y',d=>d.y-6).attr('width',12).attr('height',12).attr('tabindex',0).attr('role','button').attr('aria-label',d=>d.flag.lines.join('. '));
  flagInteraction(marks.select('.flag-diamond-hit'));
  if(!animatedFlagIds.has(root.id)) {
    animatedFlagIds.add(root.id);
    if(!reduced.matches)paths.select('.flag-ink').each(function(){const length=this.getTotalLength();d3.select(this).attr('stroke-dasharray',length).attr('stroke-dashoffset',length).transition('flag-draw').duration(500).ease(d3.easeLinear).attr('stroke-dashoffset',0).on('end',function(){d3.select(this).attr('stroke-dasharray',null).attr('stroke-dashoffset',null);});});
  }
}
let highlighting=false;
function highlight() {
  if(animation)return;
  if(highlighting){scheduleHighlight();return;}
  highlighting=true;
  try {
  flagControl();
  for(const section of document.querySelectorAll('.chart')) {
    const p=section.__data__,g=section.__geometry,m=section.__model;
    if(!g||!m)continue;
    const svg=d3.select(section).select('svg');
    svg.selectAll('.trace-ribbons,.trace-boxes').remove();
    drawFlags(svg,p,g);
    if(p.frame)continue;
    const active=hover || (!isCompare() && pinnedFocus?.[p.id]?.length ? {type:'pinned',members:pinnedFocus[p.id]} : null);
    const tracing=Boolean(active && active.members.length);
    svg.selectAll('.band').style('opacity',tracing ? 0.10 : 0.45);
    svg.selectAll('.node .box').style('opacity',tracing ? 0.35 : 1);
    svg.selectAll('.label-wrap').style('opacity',d=>isCompare()&&d.h<12&&!(hover?.type==='node'&&hover.node===d.id&&hover.c===d.c)?0:1);
    if(!active)continue;
    let subset=active.members;
    if(isCompare()) {
      const mark=hover.type==='node'?m.columns[hover.c].nodes.find(n=>n.id===hover.node):m.links[hover.c].find(r=>r.a===hover.a&&r.b===hover.b);
      subset=mark?.members||[];
    }
    const trace=FlowZoom.compute(p,view,effectivePrefixes(p),attribute,subset);
    const coloured=attribute?'profile':colour==='group'?'group':'outcome';
    const keys=keysFor(p);
    const ribbons=svg.insert('g','.nodes').attr('class','trace-ribbons').attr('pointer-events','none');
    for(const link of g.links) {
      const row=trace.links[link.c].find(r=>r.a===link.a&&r.b===link.b);
      if(!row?.w)continue;
      let offset=0;
      for(const key of keys) {
        const weight=row[coloured][key.key]||0;
        if(!weight)continue;
        const h=link.geometry.h*weight/link.w;
        ribbons.append('path').attr('d',shape({...link.geometry,sy:link.geometry.sy+offset,ty:link.geometry.ty+offset,h})).attr('fill',key.colour).attr('opacity',.9);
        offset+=h;
      }
    }
    const boxes=svg.append('g').attr('class','trace-boxes').attr('pointer-events','none');
    for(const node of g.nodes) {
      const traced=trace.columns[node.c].nodes.find(n=>n.id===node.id);
      if(!traced?.w)continue;
      boxes.append('rect').attr('x',node.x).attr('y',node.y).attr('width',14).attr('height',node.h*traced.w/node.w)
        .attr('fill',node.c===3?(p.outcomes.find(o=>o.key===node.path[0])?.colour||'#c4c7cc'):'#f2f3f5');
    }
  }
  } finally {highlighting=false;}
}

function tableData(p) {
  const current=modelFor(p),data=p.views[view].strands,n=current.answers.length;
  const totals=Array.from({length:3},()=>new Map()),heads=Array.from({length:3},()=>new Map()),matrix=new Map(),outcomes={};
  for(const i of current.answers) {
    const r=data.answers[i],sets=[];
    r.cols.forEach((col,c)=>{
      const weights=new Map();
      for(const [pi,w] of col){const key=data.paths[pi][0];weights.set(key,(weights.get(key)||0)+w);}
      for(const [k,w] of weights){totals[c].set(k,(totals[c].get(k)||0)+w);heads[c].set(k,(heads[c].get(k)||0)+1);}
      sets.push([...weights.keys()]);
    });
    for(const a of sets[0])for(const b of sets[2]) {
      const k=JSON.stringify([a,b]);matrix.set(k,(matrix.get(k)||0)+1);
    }
    outcomes[r.outcome]=(outcomes[r.outcome]||0)+1;
  }
  const label=k=>data.labels[k]||k;
  const order=c=>[...totals[c].keys()].sort((a,b)=>{
    const boxes=p.views[view].columns[c].nodes.map(n=>n.id),ai=boxes.indexOf(a),bi=boxes.indexOf(b);
    return (ai<0?999:ai)-(bi<0?999:bi)||label(a).localeCompare(label(b));
  });
  if(view==='source') {
    const opening=order(0),closing=order(2);
    return [
      {title:'Opening evidence by closing evidence (answers)',rows:[['Opening / Closing',...closing.map(label),'Total'],
        ...opening.map(a=>[label(a),...closing.map(b=>matrix.get(JSON.stringify([a,b]))||0),heads[0].get(a)]),
        ['Total',...closing.map(b=>heads[2].get(b)),n]]},
      {title:'Supporting evidence',rows:[['Source','Answers using it','Share of supporting evidence'],
        ...order(1).map(k=>[label(k),(heads[1].get(k)||0)+' of '+n,pct((totals[1].get(k)||0)/Math.max(1,n))])]},
      {title:'Outcome',rows:[['Outcome','Answers'],...p.outcomes.filter(o=>outcomes[o.key]).map(o=>[o.label,outcomes[o.key]])]}
    ];
  }
  const ranked=[...totals[2]].sort((a,b)=>b[1]-a[1]||label(a[0]).localeCompare(label(b[0]))).slice(0,12).map(([k])=>k);
  const all=new Set(totals.flatMap(m=>[...m.keys()])),other=[...all].filter(k=>!ranked.includes(k));
  const rows=[['Theme','Opening answers','Opening share','Supporting answers','Supporting share','Closing answers','Closing share']];
  for(const key of [...ranked,...(other.length?['__table_other__']:[])]) {
    const keys=key==='__table_other__'?other:[key],row=[key==='__table_other__'?'Other':label(key)];
    for(let c=0;c<3;c++) {
      const count=current.answers.filter(i=>data.answers[i].cols[c].some(([pi])=>keys.includes(data.paths[pi][0]))).length;
      row.push(count+' of '+n,pct(keys.reduce((sum,k)=>sum+(totals[c].get(k)||0),0)/Math.max(1,n)));
    }
    rows.push(row);
  }
  return [{title:'Themes',rows}];
}
function presentTables() {
  for(const section of document.querySelectorAll('.chart')) {
    let box=section.querySelector('.flow-table');
    if(!box){box=el('div','flow-table');section.append(box);}
    box.hidden=!tableMode;
    section.querySelector('.visual').hidden=tableMode||!section.__model?.mass;
    if(!tableMode)continue;
    box.replaceChildren();
    for(const data of tableData(section.__data__)) {
      box.append(el('h3',null,data.title));
      const table=el('table');
      data.rows.forEach((row,i)=>{
        const tr=el('tr');
        row.forEach((v,j)=>tr.append(el(i===0?'th':j===0?'th':'td',null,v===0?'–':v)));
        table.append(tr);
      });
      box.append(table);
    }

  }
}
function exportContext(p,model=modelFor(p)) {
  if(p.frame)return {graph_id:p.id,view:p.frame.mode,selected_answers:p.frame.count,
    fractional_mass:p.frame.mass,denominator:p.n,aggregate:true};
  const data=p.views[view].strands,measurement=p.measurement||{};
  const records=model.answers.map(i=>data.answers[i]);
  return {graph_id:p.id,view,selected_answers:model.answers.length,fractional_mass:model.mass,
    denominator:p.n,population_answers:p.n+(p.skipped||0),
    observation_ids:records.map(r=>r.id),agent_tokens:[...new Set(records.map(r=>p.agent_tokens?.[r.agent]||r.agent))].sort(),
    measurement_revision:measurement.revision||[],measurement_digest:measurement.measurement_digest||'',
    parent_dataset_digest:measurement.parent_dataset_digest||''};
}
function csvCell(value) {
  const text=Array.isArray(value)||value&&typeof value==='object'?JSON.stringify(value):String(value??'');
  return /[",\r\n]/.test(text)?'"'+text.replace(/"/g,'""')+'"':text;
}
function csvRows(p,kind) {
  const model=modelFor(p),context=exportContext(p,model),data=p.views[view].strands;
  const common=['observation_ids','agent_tokens','selected_answers','fractional_mass','denominator','population_answers','graph_id','measurement_revision','measurement_digest','parent_dataset_digest'];
  const metadata=members=>{
    const records=(members||[]).map(i=>data.answers[i]);
    const values={...context,observation_ids:records.map(r=>r.id),agent_tokens:[...new Set(records.map(r=>p.agent_tokens?.[r.agent]||r.agent))].sort()};
    return common.map(key=>values[key]);
  };
  if(kind==='nodes_csv')return [['view','column','node','label','weight','share','answers',...common],
    ...model.columns.flatMap(col=>col.nodes.filter(n=>n.w>0).map(n=>[view,col.title,n.id,n.label,n.w,model.mass?n.w/model.mass:0,n.answers,...metadata(n.members)]))];
  return [['view','from column','from','from label','to','to label','weight','answers',...common],
    ...model.links.flatMap((rows,c)=>rows.filter(r=>r.w>0).map(r=>[view,model.columns[c].title,r.a,
      model.columns[c].nodes.find(n=>n.id===r.a)?.label||r.a,r.b,
      model.columns[c+1].nodes.find(n=>n.id===r.b)?.label||r.b,r.w,r.answers,...metadata(r.members)]))];
}
function csvContent(kind) {
  const tables=models().map(p=>csvRows(p,kind));
  return [tables[0][0],...tables.flatMap(rows=>rows.slice(1))].map(row=>row.map(csvCell).join(',')).join('\r\n')+'\r\n';
}
window.__flowCSV=csvContent;
window.__flowSelection=()=>models().filter(Boolean).map(p=>exportContext(p));

function saveFile(name, content, type) {
  const a=el('a'),url=URL.createObjectURL(new Blob([content],{type}));
  a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function caption(p) {
  let text='Evidence cited by agents answering "'+(p.question||root.question||p.title)+'" ('+p.n+' answers, '+(p.agent_type||root.agent_type||'agents')+', '+(p.run_id||root.run_id||'saved run')+'). Each answer cites one opening item, one or more supporting items and one closing item; an answer with several supporting items is divided equally among them. Box height is the share of answers; threads join evidence used in the same answer and do not indicate causal steps.';
  if(focusFor(p))text+=' Showing '+modelFor(p).answers.length+' flagged answers; the previous zoom history is paused.';
  else if(zoom.length)text+=' Showing the '+modelFor(p).answers.length+' answers that pass through '+[...document.querySelectorAll('.crumb')].map(e=>e.title||e.textContent).join(' › ')+'.';
  if(flagsOn&&view==='source'&&!isCompare()&&flagEntries(p).length)text+=' Diamonds and thin lines mark answers that depart from the usual evidence of their outcome group.';
  return text;
}

$('presentation').onclick=e=>{
  const button=e.target.closest('button');if(!button)return;
  finishAnimation();clearHover();tableMode=button.dataset.value==='table';
  for(const b of $('presentation').querySelectorAll('button'))b.setAttribute('aria-pressed',b===button);
  render();
};
$('how-to-read').onclick=()=>{
  const key=$('reading-key');key.hidden=!key.hidden;
  $('how-to-read').setAttribute('aria-expanded',String(!key.hidden));
  sessionStorage.setItem('evidence-flow-key',String(!key.hidden));height();
};
$('reading-key').hidden=sessionStorage.getItem('evidence-flow-key')!=='true';
$('download').onchange=async e=>{
  const kind=e.target.value;e.target.value='';
  // Aggregate frames have no local strands. Use the same Download menu
  // and let the worker resolve the exact weights for this published frame.
  if(root.prepared && root.frame && (kind==='nodes_csv'||kind==='links_csv')){
    send('setComponentValue',{dataType:'json',value:{
      id:root.id,scope:root.scope,seq:++eventSequence,export:kind.split('_')[0]
    }});
    return;
  }
  if(kind==='nodes_csv'||kind==='links_csv')saveFile('evidence-flow-'+(kind==='nodes_csv'?'nodes':'links')+'.csv',csvContent(kind),'text/csv;charset=utf-8');
  if(kind==='caption')saveFile('evidence-flow-caption.txt',models().map(caption).join('\n\n'),'text/plain');
  if(kind==='svg'||kind==='png')await exportFigure(kind);
};
send('componentReady',{apiVersion:1});
