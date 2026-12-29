'use strict';
const $=id=>document.getElementById(id);
const send=(type,extra={})=>parent.postMessage({isStreamlitMessage:true,type:'streamlit:'+type,...extra},'*');
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e;};
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
let args=null,root=null,view='source',colour='outcome',attribute='',zoom=[],hover=null,pinnedFocus=null,lastHeight=0,lastWidth=innerWidth,notice='',animation=null;
let flagHover=null,flagNonce=0,eventSequence=Date.now();
const animatedFlagIds=new Set();
let flagsOn=sessionStorage.getItem('evidence-flow-flags')!=='false';
const remember=()=>{try{sessionStorage.setItem('evidence-flow-clarity-modes',JSON.stringify({version:2,view,colour}));}catch{}};
try{
 const saved=JSON.parse(sessionStorage.getItem('evidence-flow-clarity-modes')||'{}');
 view=saved.view||view;
 if(saved.colour==='group')colour='group';
 remember();
}catch{}
const duration=n=>reduced.matches?0:n;
const pct=w=>Math.round(100*w)+'%';
const diagramTop=26;
const number=w=>Math.abs(w-Math.round(w))<.0001?String(Math.round(w)):w.toFixed(1);
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const isCompare=()=>!!args?.compare;
const useAll=()=>!!root&&colour==='group'&&!attribute&&!!root.all_groups;
const models=()=>isCompare()?root.flows:[useAll()?root.all_groups:root];
const prefixes=()=>FlowZoom.constraints(zoom);
const focusFor=p=>!isCompare()&&pinnedFocus?.[p.id]?.length?pinnedFocus[p.id]:null;
const effectivePrefixes=p=>isCompare()||focusFor(p)?{}:prefixes();
function modelFor(p){
 if(p.frame)return frameModel(p);
 const focused=focusFor(p),model=FlowZoom.compute(p,view,effectivePrefixes(p),attribute,focused);
 if(focused){model.columns=model.columns.map(c=>({...c,nodes:c.nodes.filter(n=>n.w>0)}));model.links=model.links.map(rows=>rows.filter(r=>r.w>0));}
 return model;
}
const activeAttributes=()=>{const ms=models();return (ms[0]?.attributes||[]).filter(a=>ms.every(p=>p.attributes.some(b=>b.name===a.name&&same(b.values,a.values))));};
const keysFor=p=>{if(!attribute)return (colour==='group'?p.groups:p.outcomes)||[];const a=p.attributes.find(a=>a.name===attribute);return [...(a?.values||[]).map((v,i)=>({key:v,label:v,colour:['#c98500','#d55181','#9085e9'][i]})),...(a?.missing?[{key:'__not_recorded__',label:'Not recorded',colour:'#8e939b'}]:[])];};
function height(){const h=Math.ceil($('panel').getBoundingClientRect().height)+4;if(h!==lastHeight){lastHeight=h;send('setFrameHeight',{height:h});}}
new ResizeObserver(()=>requestAnimationFrame(height)).observe($('panel'));
function tip(event,text){$('tip').textContent=text;$('tip').hidden=false;$('tip').style.left=Math.max(3,Math.min(innerWidth-$('tip').offsetWidth-6,event.clientX+12))+'px';$('tip').style.top=Math.max(3,Math.min(innerHeight-$('tip').offsetHeight-5,event.clientY+12))+'px';}
// Geometry moving under a stationary pointer must not select a new route.
let waitForPointer=false;
function moveTrace(event,mark,p,m,type){
 if(animation)return;
 if(waitForPointer){waitForPointer=false;startTrace(event,mark,p,m,type);}
 else traceTip(event,mark,p,m,type);
}
let highlightFrame=0;
function scheduleHighlight(){
 if(highlightFrame)return;
 highlightFrame=requestAnimationFrame(()=>{highlightFrame=0;if(!animation)highlight();});
}
function clearHover(){
 clearTimeout(traceTimer);hover=null;flagHover=null;$('tip').hidden=true;
 // Removing a focused SVG mark can dispatch blur inside D3's removeChild.
 // Complete that DOM mutation before painting a replacement flag selection.
 scheduleHighlight();
}
function preparedIndices(p){
 return p.prepared&&zoom.length&&!p.frame ? {indices:FlowZoom.compute(p,view,prefixes()).answers} : {};
}
function publish(){const p=models()[0];send('setComponentValue',{dataType:'json',value:{id:p.id,scope:root.scope,view,zoom,...preparedIndices(p),seq:++eventSequence}});}
function finishAnimation(emit=true){if(animation)animation.finish(emit);}
function displayPath(p,path){const key=path.at(-1);if(key?.startsWith(FlowZoom.OTHER_PREFIX))return 'Other';return p.views[view].strands.labels[key]||key;}
function choose(p,c,node,other=null){
 if(isCompare()||tableMode||animation?.zooming)return;
 finishAnimation(false);
 if(focusFor(p)){notice='Use Back to resume zooming.';updateNotice();return;}
 const m=modelFor(p),a=m.columns[c].nodes.find(n=>n.id===node),b=other===null?null:m.columns[c+1].nodes.find(n=>n.id===other);
 if(!a||other!==null&&!b)return;
 if(same(prefixes()[c],a.path)&&(!b||same(prefixes()[c+1],b.path)))return;
 if(p.frame)return requestFrame([...p.frame.history,{c,a:node,b:other}]);
 const old=prefixes(),click={c,a:a.path,b:b?.path||null};zoom.push(click);notice='';clearHover();render(800,{direction:'in',old,click});
}
function goTo(depth){
 if(isCompare()||depth===zoom.length)return;
 if(root.frame)return requestFrame(root.frame.history.slice(0,Math.max(0,depth)));
 if(focusFor(models()[0])){notice='Use Back to resume zooming.';updateNotice();return;}
 finishAnimation(false);const old=prefixes();zoom=zoom.slice(0,Math.max(0,depth));notice='';clearHover();render(800,{direction:'out',old});
}
function renderHeading(){
 $('heading').replaceChildren();
 if(isCompare()){$('heading').append(el('h2',null,'Compare decision points'));return;}
 $('heading').append(el('h2',null,root.question||'Evidence flow'));
 if(root.group_label&&!useAll())$('heading').append(el('p',null,root.group_label));
 if(!zoom.length&&!focusFor(models()[0]))return;
 const slot=el('div','selection-slot');slot.setAttribute('aria-label','Zoom breadcrumb');$('heading').append(slot);breadcrumb();
}
function breadcrumb(){
 const slot=document.querySelector('.selection-slot');if(!slot)return;slot.replaceChildren();
 const p=models()[0];
 if(p.frame)return frameHeading(slot,p);
 if(focusFor(p)){
  const back=el('button','zoom-back','← Back');
  back.onclick=()=>sendFlag('__clear__');
  slot.append(back,el('span','crumb','Flagged selection'));
  return;
 }
 if(zoom.length){
  const count=FlowZoom.compute(p,view,FlowZoom.constraints(zoom.slice(0,-1))).answers.length;
  const back=el('button','zoom-back','← Back to '+count+(count===1?' answer':' answers'));back.onclick=()=>goTo(zoom.length-1);slot.append(back);}
 const trail=el('div','breadcrumb');slot.append(trail);
 const labels=['All answers',...zoom.map((click,i)=>{const count=FlowZoom.compute(p,view,FlowZoom.constraints(zoom.slice(0,i+1))).answers.length;if(click.observation!=null)return 'Individual response';return displayPath(p,click.a)+(click.b?' → '+displayPath(p,click.b):'')+' · '+count+' '+(count===1?'answer':'answers');})];
 labels.forEach((text,i)=>{if(i)trail.append(el('span','crumb-separator','›'));const b=el(i===labels.length-1?'span':'button','crumb',text);b.title=text;if(i<labels.length-1)b.onclick=()=>goTo(i);else b.setAttribute('aria-current','step');trail.append(b);});
 // The first and current crumbs always survive. Middle levels collapse to ….
 for(const b of [...trail.querySelectorAll('.crumb')].slice(1,-1)){if(trail.scrollWidth<=trail.clientWidth)break;b.textContent='…';b.classList.add('collapsed');}
}
function flagControl(){
 const count=(args?.flags?.[root.id]||[]).length;
 $('flags').hidden=isCompare()||!count;
 $('flags').textContent='◆ Flags '+count;
 $('flags').disabled=view!=='source';
 $('flags').title=view!=='source'?'Flags compare source tags. Switch to Source view.':'';
 $('flags').setAttribute('aria-pressed',String(flagsOn));
}
function controls(){
 const current=models()[0];
 if(current.active_view||current.frame)view=current.active_view||current.frame.mode;
 $('presentation').hidden=!!current.frame;
 $('download').hidden=!!current.frame && !root.prepared;
 for(const option of $('download').options){
  option.hidden=option.disabled=!!current.frame && !!option.value && !option.value.endsWith('_csv');
 }
 if(current.frame)tableMode=false;
 if(!['source','theme'].includes(view))view='source';
 const possible=(isCompare()?root.flows:[root.all_groups||root]).every(p=>p.groups&&p.groups.length>=2&&p.groups.length<=3);
 if(colour==='group'&&!possible){colour='outcome';remember();}
 for(const b of $('views').querySelectorAll('button'))b.hidden=b.dataset.value==='theme'&&!models()[0].has_themes;
 if(view==='theme'&&!models()[0].has_themes&&!current.active_view)view='source';
 for(const b of $('views').querySelectorAll('button')){b.setAttribute('aria-pressed',b.dataset.value===view);b.disabled=!!focusFor(models()[0]);b.title=b.disabled?'Clear flag focus below before changing evidence view.':'';}
 $('group-colour').hidden=!possible;
 $('group-colour').setAttribute('aria-pressed',String(colour==='group'&&!attribute));
 $('views').parentElement.hidden=!models()[0].has_themes||!!current.active_view||!!current.frame&&isCompare();
 const attrs=activeAttributes();if(attribute&&!attrs.some(a=>a.name===attribute))attribute='';
 $('attribute').replaceChildren(new Option('Profile attribute…',''),...attrs.map(a=>new Option(a.name,a.name)));$('attribute').value=attribute;$('attribute').hidden=!attrs.length;
 $('compare').hidden=isCompare()||!root.compare_count;$('compare').textContent='⇄ Compare '+root.compare_count+' decision points';
 flagControl();
 $('scope').textContent=useAll()?'All groups, coloured by group · Evidence rows: '+root.group_label:attribute?'Ribbons coloured by '+attribute:'';
 $('legend').replaceChildren();for(const key of keysFor(models()[0]).filter(k=>k.key!=='__open__')){const item=el('span'),sw=el('i');sw.style.background=key.colour;item.append(sw,document.createTextNode(key.label));$('legend').append(item);}
}
$('views').onclick=e=>{const b=e.target.closest('button');if(!b||b.dataset.value===view)return;if(root.frame)return requestFrame([],b.dataset.value);finishAnimation(false);const reset=zoom.length;view=b.dataset.value;zoom=[];notice=reset?'Zoom reset: the view changed.':'';remember();render(500);if(reset)publish();};
// The two graphs intern the same evidence item under different compact keys.
// Retain the longest prefix that still identifies real answers in the new scope.
function changeColour(nextColour,nextAttribute){
 finishAnimation(false);
 const previous=models()[0],wasZoomed=zoom.length;
 colour=nextColour;
 attribute=nextAttribute;
 notice='';
 const next=models()[0];
 if(previous.id!==next.id&&wasZoomed){
  const shared=Object.entries(root.item_to_all||{});
  const mapping=new Map(useAll()?shared:shared.map(([a,b])=>[b,a]));
  const translate=key=>{
   if(key.startsWith(FlowZoom.OTHER_PREFIX)){
    const keys=JSON.parse(key.slice(FlowZoom.OTHER_PREFIX.length)).map(translate).filter(Boolean);
    return keys.length?FlowZoom.OTHER_PREFIX+JSON.stringify(keys):null;
   }
   return /^~\d+$/.test(key)?mapping.get(key):key;
  };
  const retained=[];
  for(const click of zoom){
   const step=click.observation!=null?click:{c:click.c,a:click.a.map(translate),b:click.b?.map(translate)||null};
   if(step.a?.some(k=>!k)||step.b?.some(k=>!k))break;
   if(!FlowZoom.compute(next,view,FlowZoom.constraints([...retained,step])).answers.length)break;
   retained.push(step);
  }
  zoom=retained;
  if(zoom.length!==wasZoomed)notice='The previous selection is outside this group. Showing the closest matching view.';
 }
 remember();
 render(300);
 if(wasZoomed)publish();
}
$('group-colour').onclick=()=>changeColour(!attribute&&colour==='group'?'outcome':'group','');
$('attribute').onchange=()=>changeColour(colour,$('attribute').value);
$('compare').onclick=()=>{finishAnimation();send('setComponentValue',{dataType:'json',value:{compare:true,id:root.id,scope:root.scope,seq:++eventSequence}});};
$('flags').onclick=()=>{flagsOn=!flagsOn;sessionStorage.setItem('evidence-flow-flags',String(flagsOn));$('flags').setAttribute('aria-pressed',String(flagsOn));highlight();};
 document.addEventListener('keydown',e=>{if(e.key==='Escape'&&root&&!isCompare()){if(focusFor(models()[0]))sendFlag('__clear__');else if(zoom.length){e.preventDefault();goTo(zoom.length-1);}}});
window.__flowZoom=(cs,subset=null)=>{const m=FlowZoom.compute(models()[0],view,cs,'',subset);return {mass:m.mass,columns:m.columns,links:m.links};};
function shape(g){const {x1,x2,sy,ty,h}=g,mid=(x1+x2)/2;return `M${x1},${sy}C${mid},${sy} ${mid},${ty} ${x2},${ty}L${x2},${ty+h}C${mid},${ty+h} ${mid},${sy+h} ${x1},${sy+h}Z`;}
function chartGap(m){
 return isCompare()?8:m.columns.some(col=>col.nodes.length>8)?23:26;
}
function layout(p,m,width,scale,chartHeight){
 const cs=effectivePrefixes(p),opened=Object.keys(cs).length>0;
 const weights=[0,1,2].map(c=>(cs[c]&&cs[c+1])?2:cs[c]||cs[c+1]?1.4:1),sum=weights.reduce((a,b)=>a+b,0);
 const xs=[isCompare()?1:18];for(const w of weights)xs.push(xs.at(-1)+(width-133-xs[0])*w/sum);
 const nodes=[],index=new Map();
 m.columns.forEach((col,c)=>{let y=diagramTop;const gap=chartGap(m);col.nodes.forEach(n=>{const d={...n,c,x:xs[c],y,h:n.w*scale,p:p.id,key:c+'|'+n.id};nodes.push(d);index.set(d.key,d);y+=d.h+gap;});});
 const out={},inc={},bands=[],links=[];
 m.links.forEach((rows,c)=>{
  const sorted=[...rows].sort((a,b)=>index.get(c+'|'+a.a).y-index.get(c+'|'+b.a).y||index.get((c+1)+'|'+a.b).y-index.get((c+1)+'|'+b.b).y);
  sorted.forEach(r=>{
   const source=index.get(c+'|'+r.a),target=index.get((c+1)+'|'+r.b),ok=c+'|'+r.a,ik=c+'|'+r.b;
   const geometry={sy:source.y+(out[ok]||0),ty:target.y+(inc[ik]||0),x1:source.x+14,x2:target.x,h:r.w*scale};
   const link={...r,c,p:p.id,ap:source.path,bp:target.path,terminal:source.terminal&&target.terminal,geometry,d:shape(geometry),key:JSON.stringify([c,r.a,r.b])};links.push(link);
   const values=(attribute?r.profile:r[colour])||{};let offset=0;
   for(const k of keysFor(p)){const weight=values[k.key]||0;if(weight<=0)continue;const bg={...geometry,sy:geometry.sy+offset,ty:geometry.ty+offset,h:weight*scale};bands.push({...link,band:k.key,weight,fill:k.colour,geometry:bg,d:shape(bg),key:link.key+'|'+k.key});offset+=bg.h;}
   out[ok]=(out[ok]||0)+geometry.h;inc[ik]=(inc[ik]||0)+geometry.h;
  });
 });
 return {nodes,bands,links,xs,width,height:chartHeight,opened};
}
function shorten(text,width){const canvas=shorten.canvas||(shorten.canvas=document.createElement('canvas')),ctx=canvas.getContext('2d');ctx.font='12px -apple-system,BlinkMacSystemFont,Segoe UI,Arial';if(ctx.measureText(text).width<=width)return text;let s=text;while(s.length&&ctx.measureText(s+'…').width>width)s=s.slice(0,-1);return s+'…';}
function nodeLabels(merged,g,m){
 const pair=!focusFor(models()[0])&&zoom.length&&zoom.at(-1).b?zoom.at(-1).c:null;
 merged.select('text').each(function(d){
  const text=d3.select(this),left=g.opened&&pair!==null&&d.c===pair+1;
  const gap=left?g.xs[d.c]-g.xs[d.c-1]:d.c<3?g.xs[d.c+1]-g.xs[d.c]:120;
  const max=g.opened?Math.max(22,gap*(pair!==null&&(d.c===pair||d.c===pair+1)?.48:.85)-20):gap-33;
  text.attr('x',left?-6:20).attr('y',d.h/2).attr('dy','.35em').attr('text-anchor',left?'end':'start');
  text.selectAll('*').remove();
  const suffix='  '+d.answers;
  const shortName=d.label.split(',')[0];
  const shortOutcome=d.c===3&&/^(Yes|No),/i.test(d.label)&&m.columns[3].nodes.filter(n=>n.label.split(',')[0]===shortName).length===1?shortName:d.label;
  const name=text.append('tspan').text(shorten(shortOutcome,Math.max(12,max-suffix.length*5.4)));
  text.append('tspan').attr('class','share').text(suffix);
  let label=name.text();
  while(text.node().getComputedTextLength()>max&&label.length>1){label=label.replace(/…$/,'').slice(0,-1);name.text(label+'…');}
  const span=text.node().getComputedTextLength()||shorten.canvas.getContext('2d').measureText(text.text()).width;
  d3.select(this.parentNode).select('.label-bg')
    .attr('x',left?-11-span:15).attr('y',d.h/2-11).attr('width',span+10).attr('height',22);
 });
}
// A descendant starts inside the geometry of its closest visible ancestor.
function embedNodes(children,parents){
 const result=new Map(),groups=new Map();
 for(const child of children){const parent=parents.filter(p=>p.c===child.c&&FlowZoom.starts(child.path,p.path)).sort((a,b)=>b.path.length-a.path.length)[0];if(!parent)continue;const key=parent.key;if(!groups.has(key))groups.set(key,{parent,children:[]});groups.get(key).children.push(child);}
 for(const {parent,children:cs} of groups.values()){const total=cs.reduce((s,c)=>s+c.w,0);let y=parent.y;for(const c of cs){const h=parent.h*c.w/total;result.set(c.key,{x:parent.x,y,h});y+=h;}}
 return result;
}
function embedBands(children,parents){
 const result=new Map(),groups=new Map();
 for(const child of children){const parent=parents.filter(p=>p.c===child.c&&p.band===child.band&&FlowZoom.starts(child.ap,p.ap)&&FlowZoom.starts(child.bp,p.bp)).sort((a,b)=>b.ap.length+b.bp.length-a.ap.length-a.bp.length)[0];if(!parent)continue;if(!groups.has(parent.key))groups.set(parent.key,{parent,children:[]});groups.get(parent.key).children.push(child);}
 for(const {parent,children:cs} of groups.values()){const total=cs.reduce((s,c)=>s+c.weight,0);let offset=0;for(const c of cs){const h=parent.geometry.h*c.weight/total;result.set(c.key,{...parent.geometry,sy:parent.geometry.sy+offset,ty:parent.geometry.ty+offset,h});offset+=h;}}
 return result;
}
// Keep persistent input handlers outside draw's closure. Capturing the draw
// frame would retain the previous D3 exit selections after every zoom.
const markEvents='pointerenter pointermove pointerleave blur focus click keydown';
function bindMarkEvents(selection,p,m,kind){
 const activate=d=>kind==='link'?choose(p,d.c,d.a,d.b):choose(p,d.c,d.id);
 selection.on('pointerenter',(e,d)=>!waitForPointer&&startTrace(e,d,p,m,kind))
  .on('pointermove',(e,d)=>moveTrace(e,d,p,m,kind))
  .on('pointerleave blur',clearHover)
  .on('focus',(e,d)=>startTrace(e,d,p,m,kind))
  .on('click',(e,d)=>{e.stopPropagation();activate(d);})
  .on('keydown',(e,d)=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate(d);}});
}
function draw(section,p,m,scale,chartHeight,ms,motion){
 const svg=d3.select(section).select('svg'),width=section.clientWidth,g=layout(p,m,width,scale,chartHeight),old=section.__geometry;
 section.__geometry=g;section.__model=m;
 svg.selectAll('.trace-ribbons,.trace-boxes,.flag-lines,.flag-diamonds').remove();
 svg.selectAll('.node .box').style('opacity',1);
 const moving=!!motion&&duration(ms)>0&&old,animate=duration(ms)>0;
 // Keep the larger canvas until children have gathered back into their parents;
 // shrinking it early would paint the departing strands over the measures strip.
 const canvasHeight=animate&&old?Math.max(chartHeight,old.height):chartHeight;
 svg.attr('viewBox',`0 0 ${width} ${canvasHeight}`).attr('height',canvasHeight).attr('aria-label','Evidence flow for '+m.answers.length+' answers');
 svg.on('click',null);
 const titles=svg.selectAll('.column-title').data(m.columns).join('text').attr('class','column-title').attr('y',12).text((d,c)=>isCompare()&&width<520?['Opening','Supporting','Closing','Outcome'][c]:d.title);
 titles.attr('x',(_,c)=>moving?old.xs[c]:g.xs[c]);
 if(moving)titles.transition('zoom').delay(150).duration(500).ease(d3.easeCubicInOut).attr('x',(_,c)=>g.xs[c]);
 titles.selectAll('title').data(d=>[d.title]).join('title').text(d=>d);
 const startNodes=moving&&motion.direction==='in'?embedNodes(g.nodes,old.nodes):new Map(),endNodes=moving&&motion.direction==='out'?embedNodes(old.nodes,g.nodes):new Map();
 const startBands=moving&&motion.direction==='in'?embedBands(g.bands,old.bands):new Map(),endBands=moving&&motion.direction==='out'?embedBands(old.bands,g.bands):new Map();
 const bands=svg.select('.ribbons').selectAll('path').data(g.bands,d=>d.key),exitingBands=bands.exit().classed('exiting',true);
 const painted=bands.enter().append('path').attr('class','band').attr('d',d=>shape(startBands.get(d.key)||d.geometry)).style('opacity',animate?0:.45).merge(bands).attr('fill',d=>d.fill);
 const hits=svg.select('.hits').selectAll('g').data(g.links,d=>d.key).join(enter=>{const group=enter.append('g').attr('class','link');group.append('path').attr('class','hit');return group;},update=>update,exit=>exit.on(markEvents,null).remove());
 hits.select('path').attr('d',d=>d.d);hits.style('pointer-events',moving?'none':null).classed('terminal',d=>isCompare()||!!focusFor(p)||same(effectivePrefixes(p)[d.c],d.ap)&&same(effectivePrefixes(p)[d.c+1],d.bp));
 const name=(c,id)=>m.columns[c].nodes.find(n=>n.id===id);
 hits.attr('tabindex',0).attr('role','button')
  .attr('aria-label',d=>name(d.c,d.a).label+' → '+name(d.c+1,d.b).label+', '+d.answers+(d.answers===1?' answer':' answers'));
 bindMarkEvents(hits,p,m,'link');
 const nodes=svg.select('.nodes').selectAll('g.node').data(g.nodes,d=>d.key),exitingNodes=nodes.exit().classed('exiting',true);
 const entered=nodes.enter().append('g').attr('class','node').attr('transform',d=>{const s=startNodes.get(d.key)||d;return `translate(${s.x},${s.y})`;}).style('opacity',animate?0:1);
 entered.append('rect').attr('class','box').attr('width',14).attr('rx',2).attr('height',d=>(startNodes.get(d.key)||d).h);const label=entered.append('g').attr('class','label-wrap');
 label.append('rect').attr('class','label-bg').attr('rx',2);
 label.append('text').attr('class','node-label');
 const merged=entered.merge(nodes).attr('data-column',d=>d.c).attr('data-node',d=>d.id).attr('tabindex',0).attr('role','button').attr('aria-label',d=>m.columns[d.c].title+': '+d.label+', '+d.answers+(d.answers===1?' answer':' answers')).classed('tiny',d=>isCompare()&&d.h<12).classed('terminal',d=>isCompare()||!!focusFor(p)||same(effectivePrefixes(p)[d.c],d.path));
 merged.select('rect').attr('fill',d=>d.c===3?(p.outcomes.find(o=>o.key===d.path[0])?.colour||'#8e939b'):'#c4c7cc');nodeLabels(merged,g,m);
 exitingNodes.on(markEvents,null);
 bindMarkEvents(merged,p,m,'node');
 const settle=()=>{
  svg.selectAll('*').interrupt('zoom');exitingBands.remove();exitingNodes.remove();
  svg.attr('viewBox',`0 0 ${width} ${chartHeight}`).attr('height',chartHeight);
  painted.attr('d',d=>d.d).style('opacity',.45);merged.attr('transform',d=>`translate(${d.x},${d.y})`).style('opacity',1);merged.select('rect').attr('height',d=>d.h);merged.select('.label-wrap').style('opacity',null);hits.style('pointer-events',null);titles.attr('x',(_,c)=>g.xs[c]).style('opacity',1);
 };
 if(!animate){settle();highlight();return null;}
 const delay=moving?150:0,moveTime=moving?500:ms;
 if(moving){
  // Keep the clicked parent visible while unrelated flow fades for 150 ms.
  const clicked=motion.click;
  const onNode=d=>motion.member!=null?d.members.includes(motion.member):!clicked||d.c===clicked.c&&FlowZoom.starts(d.path,clicked.a)||clicked.b&&d.c===clicked.c+1&&FlowZoom.starts(d.path,clicked.b);
  const onBand=d=>motion.member!=null?d.members.includes(motion.member):!clicked||(clicked.b?d.c===clicked.c&&FlowZoom.starts(d.ap,clicked.a)&&FlowZoom.starts(d.bp,clicked.b):(d.c===clicked.c&&FlowZoom.starts(d.ap,clicked.a)||d.c+1===clicked.c&&FlowZoom.starts(d.bp,clicked.a)));
  exitingNodes.transition('zoom').duration(150).style('opacity',d=>onNode(d)?1:.12);
  exitingBands.transition('zoom').duration(150).style('opacity',d=>onBand(d)?.68:.08);
  nodes.transition('zoom').duration(150).style('opacity',d=>onNode(d)?1:.15);
  bands.transition('zoom').duration(150).style('opacity',d=>onBand(d)?.6:.15);
  if(motion.direction==='out'){
   exitingNodes.transition('zoom').delay(delay).duration(moveTime).ease(d3.easeCubicInOut).attr('transform',d=>{const end=endNodes.get(d.key)||d;return `translate(${end.x},${end.y})`;}).style('opacity',0);
   exitingNodes.select('rect').transition('zoom').delay(delay).duration(moveTime).ease(d3.easeCubicInOut).attr('height',d=>(endNodes.get(d.key)||d).h);
   exitingBands.transition('zoom').delay(delay).duration(moveTime).ease(d3.easeCubicInOut).attr('d',d=>shape(endBands.get(d.key)||d.geometry)).style('opacity',0);
  }else{exitingNodes.transition('zoom').delay(delay).duration(moveTime).style('opacity',0);exitingBands.transition('zoom').delay(delay).duration(moveTime).style('opacity',0);}
  exitingNodes.select('.label-wrap').transition('zoom').duration(150).style('opacity',0);
  merged.select('.label-wrap').style('opacity',0).transition('zoom').delay(650).duration(150).style('opacity',d=>isCompare()&&d.h<12?0:1);
  d3.select('.breadcrumb').style('opacity',0).transition('zoom').delay(650).duration(150).style('opacity',1);
 }else{
  exitingNodes.transition('zoom').duration(ms).style('opacity',0);
  exitingBands.transition('zoom').duration(ms).style('opacity',0);
 }
 painted.transition('zoom').delay(delay).duration(moveTime).ease(d3.easeCubicInOut).attr('d',d=>d.d).style('opacity',.45);
 merged.transition('zoom').delay(delay).duration(moveTime).ease(d3.easeCubicInOut).attr('transform',d=>`translate(${d.x},${d.y})`).style('opacity',1);
 merged.select('rect').transition('zoom').delay(delay).duration(moveTime).ease(d3.easeCubicInOut).attr('height',d=>d.h);
 return settle;
}
function metricText(p,key){const m=p.views[view].measures;if(key==='top_outcome')return m.top_outcome?[pct(m.top_outcome[0])+' · '+m.top_outcome[1],'']:['No answers',''];const v=m[key];return v?['about '+v[0].toFixed(1)+' '+p.views[view].noun,v[1]+' · '+pct(v[2])]:['Too few answers',''];}
function updateNotice(){for(const section of document.querySelectorAll('.chart')){const p=section.__data__;section.querySelector('.notice').textContent=notice||[p.n<3&&p.n?'Only '+p.n+' '+(p.n===1?'answer':'answers'):'',p.skipped?p.skipped+' answers without recorded steps are left out.':''].filter(Boolean).join(' · ');}}
function compareTable(){
 $('comparison').replaceChildren();if(!isCompare())return;
 const table=el('table'),head=el('tr');for(const h of ['Decision point','Most common outcome','Closing evidence'])head.append(el('th',null,h));const thead=el('thead');thead.append(head);table.append(thead);const body=el('tbody');for(const p of models()){const row=el('tr');row.append(el('td',null,p.title));for(const k of ['top_outcome','rest']){const [main,sub]=k==='rest'?[closingText(p,modelFor(p),2),'']:metricText(p,k),td=el('td',null,main);if(sub)td.append(el('small',null,sub));row.append(td);}body.append(row);}table.append(body);$('comparison').append(table);
}
function render(ms=0,motion=null){
 if(!root)return;waitForPointer=true;clearHover();controls();renderHeading();
 const ps=models(),msByP=ps.map(modelFor),opened=!isCompare()&&!focusFor(ps[0])&&zoom.length>0;
 const maxNodes=Math.max(1,...msByP.flatMap(m=>m.columns.map(c=>c.nodes.length)));
 const chartHeight=Math.max(maxNodes*30+diagramTop,opened?(maxNodes>8?460:380):(view==='theme'?380:350));
 const maxGaps=Math.max(0,...msByP.flatMap(m=>m.columns.map(c=>(c.nodes.length-1)*chartGap(m))));
 const mass=Math.max(1e-12,...msByP.map(m=>m.mass)),scale=(chartHeight-diagramTop-maxGaps)/mass;
 $('charts').style.setProperty('--count',ps.length);$('charts').classList.toggle('compare',isCompare());
 const sections=d3.select('#charts').selectAll('section').data(ps,(_,i)=>i).join(enter=>{const s=enter.append('section').attr('class','chart');s.append('h3');s.append('p').attr('class','question');const stage=s.append('div').attr('class','visual');
 const svg=stage.append('svg').attr('role','group');
 stage.append('div').attr('class','response');
 stage.append('div').attr('class','source-list');svg.append('g').attr('class','ribbons');svg.append('g').attr('class','hits');svg.append('g').attr('class','nodes');s.append('p').attr('class','guide');s.append('p').attr('class','empty');s.append('p').attr('class','notice');return s;});
 const finishers=[];
 answerControls(ps[0],msByP[0]);
 sections.each(function(p,i){
  const m=msByP[i],guide=this.querySelector('.guide');
  const stage=this.querySelector('.visual'),before=stage.offsetHeight;
  guide.hidden=isCompare()||m.answers.length<2||tableMode;
  guide.textContent=this.clientWidth<600?'Select a label to narrow the answers. Counts show distinct answers.':
   'Select a box or ribbon to narrow the answers. Counts show distinct answers. Ribbon widths split each answer across its supporting items.';
  this.querySelector('h3').textContent=isCompare()?p.title:'';
  this.querySelector('h3').hidden=!isCompare();
  this.querySelector('.question').textContent=isCompare()?p.question:'';
  this.querySelector('.question').hidden=!isCompare();
  this.querySelector('.empty').textContent=m.mass?'':'These answers have no recorded reasoning steps in this thread.';
  this.querySelector('.empty').hidden=!!m.mass;
  if(m.mass){
   const f=draw(this,p,m,scale,chartHeight,ms,motion);
   if(f)finishers.push(f);
  }else{this.__geometry=null;this.__model=m;}
  const settle=presentChart(this,p,m,ms,motion,before);
  if(settle)finishers.push(settle);
 });
 updateNotice();presentTables();compareTable();requestAnimationFrame(height);
 if(duration(ms)>0&&finishers.length){const current={zooming:!!motion,finish:(emit=true)=>{if(animation!==current)return;clearTimeout(current.timer);for(const f of finishers)f();d3.select('.breadcrumb').interrupt('zoom').style('opacity',1);animation=null;highlight();if(motion&&!motion.local&&emit)publish();}};animation=current;current.timer=setTimeout(current.finish,ms);}
 else if(motion&&!motion.local)publish();
}
window.addEventListener('resize',()=>{if(innerWidth===lastWidth)return;lastWidth=innerWidth;clearTimeout(window.resizeTimer);window.resizeTimer=setTimeout(()=>{finishAnimation();render(0);},60);});
window.addEventListener('message',e=>{
 if(e.source!==parent)return;
 if(e.data?.type==='ep-focus-flag'&&root&&e.data.scope===root.scope){
  if(e.data.key==='__clear__'||flagEntries(models()[0]).some(f=>f.key===e.data.key))sendFlag(e.data.key);
  return;
 }
 if(e.data?.type!=='streamlit:render')return;
 const next=e.data.args.records?.[0] ?? e.data.args,newId=root?.id!==next.payload.id||root?.scope!==next.payload.scope,enterCompare=next.compare&&!args?.compare,previous=root,previousFlags=args?.flags;
 const expand=p=>{for(const a of p.attributes||[])if(!a.assignments)a.assignments=a.assignment_codes.map(i=>i===null?null:a.values[i]);for(const m of Object.values(p.views||{})){const s=m.strands;if(s&&!s.labels)s.labels=p.detail_labels||{};if(s&&!s.paths)s.paths=s.path_codes.map(path=>path.map(i=>s.path_labels[i]));}if(p.all_groups)expand(p.all_groups);for(const f of p.flows||[])expand(f);};expand(next.payload);
 args=next;root=next.payload;
 const focusChanged=!same(pinnedFocus,next.focus||null),flagsChanged=!same(previousFlags,next.flags);
 pinnedFocus=next.focus||null;
 if(!newId){
  // Browser-owned zoom survives every same-data echo, including stale histories.
  // No redraw, transition interruption, selection reset or frame-height report.
  if(previous.compare_count!==root.compare_count){$('compare').hidden=isCompare()||!root.compare_count;$('compare').textContent='⇄ Compare '+root.compare_count+' decision points';}
  if(focusChanged||flagsChanged){clearTimeout(traceTimer);hover=null;flagHover=null;$('tip').hidden=true;if(focusChanged){finishAnimation(false);render(800,{direction:pinnedFocus?'in':'out',local:true,member:pinnedFocus?.[models()[0].id]?.[0]});}else highlight();}
  return;
 }
 finishAnimation(false);
 if(previous?.id!==root.id)animatedFlagIds.clear();
 const restored=root.zoom;
 if(root.frame){
  const prior=previous?.frame;
  zoom=root.frame.history.map(step=>({c:step.c,a:[step.a],b:step.b?[step.b]:null}));
  notice='';
  const sameGraph=prior&&previous.id===root.id&&prior.key===root.frame.key;
  const changedMode=sameGraph&&prior.mode!==root.frame.mode;
  const direction=sameGraph&&prior.history.length>zoom.length?'out':'in';
  render(sameGraph?changedMode?500:800:0, sameGraph&&!changedMode?{direction,local:true}:null);
  return;
 }
 zoom=restored&&restored.scope===root.scope&&[root.id,root.all_groups?.id].includes(restored.id)?restored.zoom||[]:[];
 if(restored&&zoom.length&&['source','theme'].includes(restored.view)){
  view=restored.view;
  if(root.all_groups){colour=restored.id===root.all_groups.id?'group':'outcome';attribute='';}
 }
 notice='';clearHover();
 if(enterCompare){view='source';colour='outcome';attribute='';remember();}
 render(0);
});

