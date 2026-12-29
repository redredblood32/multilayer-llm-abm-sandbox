"use strict";
// One block per decision, one row per cohort, one bar segment per outcome.
// Click a row to open every answer in the cohort; click a segment to open only the answers with that outcome.
const send=(type,extra={})=>parent.postMessage({isStreamlitMessage:true,type:"streamlit:"+type,...extra},"*");
const list=document.getElementById("list"), tip=document.getElementById("tip");
let args, selected={cohort:null,action:null};

const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e;};
const pct=(n,total)=>total?Math.round(100*n/total)+"%":"0%";
const colour=i=>args.colours[i]||"#8e939b";

function pick(cohort,action){
  selected={cohort,action};paint();
  send("setComponentValue",{dataType:"json",value:{cohort,action}});
}
function paint(){
  for(const group of list.querySelectorAll('.cohort-group')){
    const on=group.dataset.group===selected.group;
    group.classList.toggle('selected-group',on);
    group.querySelector('.group-select').setAttribute('aria-pressed',String(on&&!selected.agent));
    for(const member of group.querySelectorAll('.agent-select')){
      const active=on&&member.dataset.agent===selected.agent;
      member.classList.toggle('selected-agent',active);
      member.setAttribute('aria-pressed',String(active));
    }
  }
  for(const row of list.querySelectorAll(".row")){
    const on=row.dataset.cohort===selected.cohort;
    row.classList.toggle("sel",on);row.classList.toggle("filtered",on&&!!selected.action);
    for(const seg of row.querySelectorAll(".seg"))seg.classList.toggle("on",on&&seg.dataset.action===selected.action);
  }
}
function pickGroup(group,agent=null){
  selected={group,agent};paint();
  send('setComponentValue',{dataType:'json',value:{...selected,scope:args.scope,nonce:Date.now()}});
}
function renderGroups(){
  list.replaceChildren();
  document.getElementById('panel').setAttribute('aria-label','Cohorts and their agents');
  for(const group of args.groups){
    const block=el('section','decision cohort-group');block.dataset.group=group.id;
    const heading=el('button','name group-select');heading.type='button';
    heading.append(el('b',null,group.name),el('small',null,group.n+(group.n===1?' answer':' answers')+' · '+group.agents+(group.agents===1?' agent':' agents')));
    heading.onclick=()=>pickGroup(group.id);
    block.append(heading);
    if(group.label && group.label!=='All answers')block.append(el('p','group-definition',group.label));
    const agents=el('div','agent-list');
    for(const member of group.members){
      const button=el('button','agent-select');button.type='button';button.dataset.agent=member.agent;
      button.append(el('span',null,member.label??member.agent),el('small',null,member.n+' '+(member.n===1?'answer':'answers')));
      button.onclick=()=>pickGroup(group.id,selected.group===group.id&&selected.agent===member.agent?null:member.agent);
      agents.append(button);
    }
    block.append(agents);list.append(block);
  }
  paint();
}
function showTip(event,text){
  tip.textContent=text;tip.hidden=false;
  tip.style.left=Math.max(4,Math.min(innerWidth-tip.offsetWidth-8,event.clientX+12))+"px";
  tip.style.top=Math.max(4,Math.min(innerHeight-tip.offsetHeight-8,event.clientY+14))+"px";
}
function cohortRow(decision,cohort,split){
  const row=el("div","row"+(split?" split":""));row.dataset.cohort=cohort.id;
  const name=el("button","name");name.type="button";
  name.append(el("b",null,split?cohort.label:"All answers"));
  name.title="Show the paths behind every answer in this group";
  name.onclick=()=>pick(cohort.id,null);
  const bar=el("div","bar");
  decision.options.forEach(([key,label],i)=>{
    const count=cohort.counts[i];if(!count)return;
    const seg=el("button","seg",count/cohort.n>=.09?pct(count,cohort.n):"");seg.type="button";
    seg.dataset.action=key;seg.style.flex=count+" 1 0";seg.style.background=colour(i);
    seg.setAttribute("aria-label",label+": "+count+" of "+cohort.n+" answers");
    const text=label+"\n"+count+" of "+cohort.n+" answers ("+pct(count,cohort.n)+")\nClick to see these paths";
    seg.onpointermove=e=>showTip(e,text);seg.onpointerleave=()=>{tip.hidden=true;};
    seg.onclick=e=>{e.stopPropagation();pick(cohort.id,selected.cohort===cohort.id&&selected.action===key?null:key);};
    bar.append(seg);
  });
  row.append(name);if(decision.options.length)row.append(bar);return row;
}
function render(){
  list.replaceChildren();
  if(!args.decisions.length){list.append(el("p","empty","No answers match the current population."));return;}
  for(const d of args.decisions){
    const block=el("section","decision"),head=el("div","dhead");
    head.append(el("h2",null,d.title),el("span","meta",d.meta));
    block.append(head);
    const legend=el("div","legend"),totals=d.options.map((_,i)=>d.cohorts.reduce((sum,c)=>sum+c.counts[i],0));
    d.options.forEach(([,label],i)=>{
      const item=el("span",totals[i]?null:"none"),sw=el("i");sw.style.background=colour(i);
      item.append(sw,document.createTextNode(label+(totals[i]?"":" · nobody")));legend.append(item);
    });
    if(d.options.length)block.append(legend);
    const split=d.cohorts.length>1||d.cohorts[0].label!=="All answers";
    for(const c of d.cohorts)block.append(cohortRow(d,c,split));
    if(d.note){const note=el("p","note");note.append(el("b",null,d.note[0]),document.createTextNode(d.note[1]));block.append(note);}
    list.append(block);
  }
  paint();
  const chosen=list.querySelector(".row.sel");if(chosen)chosen.closest(".decision").scrollIntoView({block:"nearest"});
}
// Inside a bordered Streamlit panel the parent owns the only scrollbar.
const fitList = new ResizeObserver(() => {
  if (args?.height === null) send("setFrameHeight",{height:Math.ceil(list.getBoundingClientRect().height)});
});
window.addEventListener("message",e=>{
  if(e.source!==parent||e.data.type!=="streamlit:render")return;
  const next=e.data.args.records?.[0] ?? e.data.args,same=args&&JSON.stringify([args.decisions,args.groups])===JSON.stringify([next.decisions,next.groups]);
  args=next;selected={...next.selected};
  document.body.classList.toggle("embedded",next.height===null);
  if(next.height===null) fitList.observe(list);
  else {fitList.disconnect();send("setFrameHeight",{height:next.height});}
  if(same)paint();else if(args.groups)renderGroups();else render();
});
send("componentReady",{apiVersion:1});
