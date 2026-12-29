"use strict";

const $ = id => document.getElementById(id);
const element = (tag, text) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
};
const send = (type, fields) => parent.postMessage({isStreamlitMessage:true, type:"streamlit:"+type, ...fields}, "*");
const signed = n => n === null ? "—" : (n > 0 ? "+" : "") + n.toFixed(2);
const amount = (n,noun) => n+" "+noun+(n===1?"":"s");
const scoreClass = n => n === null ? "undefined" : n < 0 ? "negative" : "positive";
let args, model, anchor, partner, context, previousPlaneSelection;

function colour(phi) {
  if (phi === null) return "#1b1c1f";
  const neutral = [42,44,48], end = phi < 0 ? [219,142,182] : [121,217,153];
  return "rgb(" + neutral.map((v,k) => Math.round(v+(end[k]-v)*Math.abs(phi))).join(",") + ")";
}
const columns = () => model.columns ?? model.labels;
function pairOrder() {
  const mode = $("order").value;
  const priority = i => {
    const value = model.phi[anchor][i];
    if (value === null) return -Infinity;
    if (mode === "strength") return Math.abs(value);
    return mode === "negative" ? -value : value;
  };
  return columns().map((_,i)=>i).filter(i=>columns()[i].id!==model.labels[anchor].id)
    .sort((a,b)=>priority(b)-priority(a) || columns()[a].name.localeCompare(columns()[b].name));
}
function expected(i,j) {
  return model.n ? model.labels[i].answers * columns()[j].answers / model.n : 0;
}
function description(i,j) {
  const a=model.labels[i], b=columns()[j];
  const score=model.phi[i][j];
  return a.name+" × "+b.name+" · "+(score===null?"undefined (constant label)":"φ "+signed(score))+
    " · "+model.both[i][j]+" both · "+expected(i,j).toFixed(1)+" expected";
}
function selectPair(i,j) {
  anchor=i; partner=(j!==undefined && columns()[j].id!==model.labels[i].id) ? j : pairOrder()[0];
  $("anchor").value=anchor;
  drawSelection();
}
function fitCells() {
  if(!model) return;
  const width=$("matrixScroll").clientWidth;
  if(width) $("matrix").style.setProperty("--cell",Math.max(13,Math.min(25, Math.floor((width-166)/Math.max(1,columns().length))-1))+"px");
}
function drawMatrix(){
  const table=$("matrix"),head=element("thead"), titles=element("tr"), body=element("tbody");
  titles.append(element("th"));
  for(const label of columns()){
    const th=element("th");th.scope="col";th.title=label.name;th.append(element("span",label.name));titles.append(th);
  }
  head.append(titles);
  model.labels.forEach((a,i)=>{
    const tr=element("tr"),th=element("th"),name=element("button",a.name);
    th.scope="row";name.className="rowLabel";name.title=a.name;name.onclick=()=>selectPair(i);th.append(name);tr.append(th);
    columns().forEach((b,j)=>{
      const td=element("td"), score=model.phi[i][j];
      const cell=element("button",score===null?"–":"");cell.className="cell";
      cell.style.background=colour(score);cell.dataset.row=i;cell.dataset.col=j;cell.tabIndex=-1;
      cell.title=description(i,j);cell.setAttribute("aria-label",cell.title);
      cell.onclick=()=>selectPair(i,j);
      cell.onfocus=cell.onmouseenter=()=>{$("readout").textContent=cell.title;};
      cell.onkeydown=e=>{
        const delta={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[e.key];
        if(!delta)return;
        const next=body.rows[i+delta[0]]?.cells[j+delta[1]+1]?.querySelector(".cell");
        if(next){e.preventDefault();next.focus();}
      };
      td.append(cell);tr.append(td);
    });
    body.append(tr);
  });
  table.replaceChildren(head,body);fitCells();
}
function drawRanks(){
  const rows=pairOrder().map(j=>{
    const other=columns()[j], score=model.phi[anchor][j];
    const row=element("tr"), title=element("td"), button=element("button",other.name);
    title.append(button,element("small",amount(other.answers,"answer")+" · "+amount(other.agents,"agent")));
    row.append(title,element("td",model.both[anchor][j]),element("td",expected(anchor,j).toFixed(1)),element("td",signed(score)));
    row.lastChild.className=scoreClass(score);row.classList.toggle("active",j===partner);
    row.onclick=()=>selectPair(anchor,j);return row;
  });
  $("rankBody").replaceChildren(...rows);
}
function drawSelection(){
  for(const el of $("matrix").querySelectorAll(".chosen,.active"))el.classList.remove("chosen","active");
  $("matrix").tBodies[0].rows[anchor].querySelector(".rowLabel").classList.add("active");
  const old=$("matrix").querySelector('.cell[tabindex="0"]');if(old)old.tabIndex=-1;
  const cell=$("matrix").tBodies[0].rows[anchor].cells[(partner??anchor)+1].firstChild;cell.tabIndex=0;
  cell.classList.add("chosen");
  drawRanks();
  if(partner===undefined){$("readout").textContent="This selection contains one label.";return;}
  const otherRow=model.labels.findIndex(l=>l.id===columns()[partner].id);
  const otherCol=columns().findIndex(l=>l.id===model.labels[anchor].id);
  if(otherRow>=0 && otherCol>=0)$("matrix").tBodies[0].rows[otherRow].cells[otherCol+1].firstChild.classList.add("chosen");
  $("readout").textContent=description(anchor,partner);
}
$("anchor").onchange=e=>selectPair(+e.target.value);
$("order").onchange=drawRanks;
$("time").onchange=e=>send("setComponentValue",{dataType:"json",value:{step:+e.target.value,payload_id:args.payload_id,seq:crypto.randomUUID()}});
$("matrix").onmouseleave=()=>{if(partner!==undefined)$("readout").textContent=description(anchor,partner);};

window.addEventListener("message",e=>{
  if(e.source!==parent||e.data.type!=="streamlit:render")return;
  const next=e.data.args;
  if(args && args.payload_id===next.payload_id && args.step===next.step &&
      args.plane_selection===next.plane_selection && context===JSON.stringify(next.context))return;
  const sameContext=context===JSON.stringify(next.context);
  const oldAnchor=sameContext?model?.labels[anchor]?.id:null,oldPartner=sameContext?columns()[partner]?.id:null;
  const followPlane=next.plane_selection && (!sameContext || next.plane_selection!==previousPlaneSelection);
  args=next;model=args.model;context=JSON.stringify(args.context);previousPlaneSelection=args.plane_selection;
  const coverage=model.coverage;
  $("coverage").textContent="N = "+amount(model.n,"eligible answer")+" · "+amount(model.agents,"agent")+" · "+coverage.frozen+" frozen · "+coverage.unknown+
    " without recorded semantic status · "+coverage.excluded+" excluded · outer population and selected time window";
  $("view").hidden=false;
  $("timeLabel").hidden=args.times.length<2;
  $("time").replaceChildren(...args.times.map((time,i)=>new Option((args.cumulative?"Up to point ":"Point ")+time,i)));$("time").value=args.step;
  $("anchor").replaceChildren(...model.labels.map((l,i)=>new Option(l.name,i)));
  let i=model.labels.findIndex(l=>l.id===(followPlane?args.plane_selection:oldAnchor));
  if(i<0)i=model.labels.findIndex(l=>l.name==="Evacuation Guidance");
  if(i<0)i=0;
  const j=followPlane?-1:columns().findIndex(l=>l.id===oldPartner);
  drawMatrix();selectPair(i,j>=0?j:undefined);
});
new ResizeObserver(()=>send("setFrameHeight",{height:Math.ceil($("view").getBoundingClientRect().height)+2})).observe($("view"));
new ResizeObserver(fitCells).observe($("matrixScroll"));
send("componentReady",{apiVersion:1});send("setFrameHeight",{height:110});
