'use strict';

function printFigure(p) {
  const model=modelFor(p),width=482.4;
  const maxNodes=Math.max(...model.columns.map(c=>c.nodes.length));
  const height=Math.min(396,Math.max(252,150+maxNodes*17));
  const namespace='http://www.w3.org/2000/svg';
  const svg=document.createElementNS(namespace,'svg');
  svg.setAttribute('xmlns',namespace);
  svg.setAttribute('width','6.7in');
  svg.setAttribute('height',(height/72)+'in');
  svg.setAttribute('viewBox','0 0 '+width+' '+height);
  const append=(tag,attrs,text)=>{
    const node=document.createElementNS(namespace,tag);
    for(const [key,value] of Object.entries(attrs))node.setAttribute(key,value);
    if(text!==undefined)node.textContent=text;
    svg.append(node);return node;
  };
  append('metadata',{},JSON.stringify(exportContext(p,model)));
  append('rect',{width,height,fill:'#ffffff'});
  const gap=6,top=23,bottom=10,scale=(height-top-bottom-(maxNodes-1)*gap)/model.mass;
  const x=[10,130,250,370],nodes=new Map();
  model.columns.forEach((col,c)=>{
    append('text',{x:x[c],y:12,'font-family':'Times New Roman, Liberation Serif, serif','font-size':8.5,fill:'#1a1a1a'},col.title);
    let y=top;
    col.nodes.forEach(n=>{nodes.set(c+'|'+n.id,{...n,c,x:x[c],y,h:n.w*scale});y+=n.w*scale+gap;});
  });
  const outgoing={},incoming={},printedLinks=[];
  model.links.forEach((rows,c)=>rows.forEach(row=>{
    const a=nodes.get(c+'|'+row.a),b=nodes.get(c+1+'|'+row.b),ak=c+'|'+row.a,bk=c+'|'+row.b;
    const geometry={x1:a.x+7,x2:b.x,sy:a.y+(outgoing[ak]||0),ty:b.y+(incoming[bk]||0),h:row.w*scale};
    append('path',{d:shape(geometry),fill:'#d9d9d9'});
    printedLinks.push({...row,c,geometry,key:JSON.stringify([c,row.a,row.b])});
    outgoing[ak]=(outgoing[ak]||0)+geometry.h;incoming[bk]=(incoming[bk]||0)+geometry.h;
  }));
  let printedFlags={lines:[],diamonds:[]};
  if(flagsOn&&view==='source'&&!isCompare()&&!focusFor(p)) {
    printedFlags=flagGeometry(p,{nodes:[...nodes.values()],links:printedLinks});
    for(const line of printedFlags.lines.filter(d=>d.order<6))
      append('path',{d:line.d,fill:'none',stroke:'#1a1a1a','stroke-width':.85,'stroke-linecap':'round'});
  }
  const context=document.createElement('canvas').getContext('2d');
  context.font='8.5px Times New Roman';
  for(const node of nodes.values()) {
    const outcomeIndex=p.outcomes.findIndex(o=>o.key===node.path[0]);
    const shades=['#505050','#999999','#c0c0c0'];
    append('rect',{x:node.x,y:node.y,width:7,height:node.h,fill:node.c===3?shades[Math.max(0,outcomeIndex)%3]:'#707070'});
    const text=node.label+' '+boxNumber(node,model),maxWidth=104,words=text.split(' ');
    const lines=[];let line='';
    for(const word of words) {
      const next=line?line+' '+word:word;
      if(context.measureText(next).width>maxWidth&&line){lines.push(line);line=word;}else line=next;
    }
    if(line)lines.push(line);
    // Tiny marks retain their count in the data/table; avoid unreadable labels.
    if(node.h<7.5)continue;
    const maxLines=Math.max(1,Math.floor((node.h+gap)/10));
    const label=append('text',{x:node.x+10,y:node.y+Math.max(8,node.h/2-(Math.min(maxLines,lines.length)-1)*5),
      'font-family':'Times New Roman, Liberation Serif, serif','font-size':8.5,fill:'#1a1a1a'});
    lines.slice(0,maxLines).forEach((line,i)=>{
      const span=document.createElementNS(namespace,'tspan');span.setAttribute('x',node.x+10);span.setAttribute('dy',i?10:0);
      span.textContent=i===maxLines-1&&lines.length>maxLines?line.replace(/.$/,'…'):line;label.append(span);
    });
  }
  for(const diamond of printedFlags.diamonds) {
    append('path',{d:`M${diamond.x},${diamond.y-3.5}L${diamond.x+3.5},${diamond.y} ${diamond.x},${diamond.y+3.5} ${diamond.x-3.5},${diamond.y}Z`,fill:'#1a1a1a'});
    if(diamond.flag.members.length>1)append('text',{x:diamond.x-7,y:diamond.y+3.5,'text-anchor':'end','font-family':'Times New Roman, Liberation Serif, serif','font-size':7.5,fill:'#1a1a1a'},diamond.flag.members.length);
  }
  return {text:new XMLSerializer().serializeToString(svg),height};
}
function pngResolution(bytes) {
  const chunk=new Uint8Array(21),view=new DataView(chunk.buffer);
  view.setUint32(0,9);chunk.set([112,72,89,115],4);
  view.setUint32(8,11811);view.setUint32(12,11811);chunk[16]=1;
  let crc=0xffffffff;
  for(const value of chunk.slice(4,17)) {
    crc^=value;
    for(let bit=0;bit<8;bit++)crc=(crc>>>1)^((crc&1)?0xedb88320:0);
  }
  view.setUint32(17,(crc^0xffffffff)>>>0);
  const result=new Uint8Array(bytes.length+chunk.length);
  result.set(bytes.slice(0,33));result.set(chunk,33);result.set(bytes.slice(33),54);
  return result;
}
async function exportFigure(kind) {
  // Export each comparison panel separately to keep the figure width consistent.
  for(const [index,p] of models().entries()) {
    const figure=printFigure(p),suffix=isCompare()?'-'+(index+1):'';
    if(kind==='svg'){saveFile('evidence-flow'+suffix+'.svg',figure.text,'image/svg+xml');continue;}
    const blob=new Blob([figure.text],{type:'image/svg+xml'}),url=URL.createObjectURL(blob);
    const image=new Image();
    try {
      await new Promise((resolve,reject)=>{image.onload=resolve;image.onerror=reject;image.src=url;});
      const canvas=document.createElement('canvas');canvas.width=2010;canvas.height=Math.round(figure.height/72*300);
      const context=canvas.getContext('2d');context.fillStyle='#ffffff';context.fillRect(0,0,canvas.width,canvas.height);
      context.drawImage(image,0,0,canvas.width,canvas.height);
      const png=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
      saveFile('evidence-flow'+suffix+'.png',pngResolution(new Uint8Array(await png.arrayBuffer())),'image/png');
    } finally {URL.revokeObjectURL(url);}
  }
}
