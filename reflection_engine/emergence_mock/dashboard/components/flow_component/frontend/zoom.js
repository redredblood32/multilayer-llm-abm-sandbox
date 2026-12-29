'use strict';
/* Pure reference maths mirrored by emergence.flow.zoom. No DOM or round trips. */
const FlowZoom=(()=>{
 const SEP='\u001f',OTHER='__other__',OTHER_PREFIX='\u001eother:';
 const families=['Surroundings','Announcement','Agent message','Message','Message history','Network','Earlier decision','Decision just made','Profile','Pathway','Other','No step recorded'];
 const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 const starts=(path,prefix)=>{
  const token=prefix.at(-1);
  if(token?.startsWith(OTHER_PREFIX)){const parent=prefix.slice(0,-1);return parent.every((v,i)=>path[i]===v)&&JSON.parse(token.slice(OTHER_PREFIX.length)).includes(path[parent.length]);}
  return prefix.every((v,i)=>path[i]===v);
 };
 function constraints(history){
  const cs={};
  for(const {c,a,b,observation} of history){
   if(observation!==undefined){cs.observation=observation;continue;}
   cs[c]=a;
   if(b)cs[c+1]=b;
  }
  return cs;
 }
 const add=(m,k,w)=>m.set(k,(m.get(k)||0)+w);
 function compute(p,view,cs={},attribute='',subset=null){
  const original=p.views[view],data=original.strands,labels=data.labels||p.detail_labels;
  const constrained=Object.keys(cs).length>0;
  const totals=Array.from({length:4},()=>new Map()),paths=new Map(),records=[];
  const expandable=totals.map(()=>new Set());
  const attr=p.attributes?.find(a=>a.name===attribute);
  const assigned=i=>attr.assignments?attr.assignments[i]:attr.values[attr.assignment_codes[i]];
  data.answers.forEach((r,i)=>{
   if(cs.observation!==undefined&&cs.observation!==r.id)return;
   const cols=r.cols.map(col=>{const total=col.reduce((s,pair)=>s+pair[1],0);return col.map(([pi,w])=>[data.paths[pi],w/total]);});
   cols.push([[[r.outcome],1]]);
   let z=1;
   const matching=cols.map((col,c)=>{const matches=col.filter(([path])=>!cs[c]||starts(path,cs[c])),w=matches.reduce((s,pair)=>s+pair[1],0);if(cs[c])z*=w;return {matches,w};});
   if(!z)return;
   const distributions=matching.map(({matches,w},c)=>{
    const prefix=cs[c]||[],depth=prefix.length-(prefix.at(-1)?.startsWith(OTHER_PREFIX)?1:0),dist=new Map();
    for(const [path,weight] of matches){
     const child=path.slice(0,depth+1),id=child.join(SEP);
     if(child.length<path.length)expandable[c].add(id);
     paths.set(id,child);
     add(dist,id,weight/w);
    }
    for(const [id,share] of dist)add(totals[c],id,z*share);
    return dist;
   });
   records.push({i,r,z,distributions});
  });
  const folds=[],columns=totals.map((total,c)=>{
   const prefix=cs[c]||[],opened=prefix.at(-1)?.startsWith(OTHER_PREFIX),parent=opened?prefix.slice(0,-1):prefix;
   const label=id=>labels[paths.get(id).at(-1)]||paths.get(id).at(-1);
   // A stable lexical tie break is shared with Python; a wire rounding tie is tiny.
   const ranked=[...total.keys()].sort((a,b)=>total.get(b)-total.get(a)||compare(label(a),label(b)));
   let keep=c===3&&!prefix.length||opened?ranked:ranked.slice(0,prefix.length?12:6);
   if(!constrained&&c<3)keep=ranked.filter(id=>data.retained[c].includes(paths.get(id)[0]));
   const omitted=ranked.filter(id=>!keep.includes(id)),otherPath=[...parent,OTHER_PREFIX+JSON.stringify(omitted.map(id=>paths.get(id).at(-1)))];
   const otherId=prefix.length?otherPath.join(SEP):OTHER;
   paths.set(otherId,otherPath);
   const fold=new Map(),weights=new Map();
   for(const [id,w] of total){const target=keep.includes(id)?id:otherId;fold.set(id,target);add(weights,target,w);}
   folds.push(fold);
   const order=original.columns[c].nodes.map(n=>n.id);
   const ids=[...weights.keys()].sort((a,b)=>{
    if(a===otherId||b===otherId){if(!constrained&&!prefix.length)return order.indexOf(a)-order.indexOf(b);return a===otherId?1:-1;}
    if(!prefix.length){if(c===3||!constrained)return order.indexOf(a)-order.indexOf(b);if(view==='source')return families.indexOf(a)-families.indexOf(b)||compare(a,b);}
    return weights.get(b)-weights.get(a)||compare(label(a),label(b));
   });
   return {title:original.columns[c].title,nodes:ids.map(id=>({id,path:paths.get(id),label:id===otherId?(prefix.length?`Other (${omitted.length} more)`:'Other'):label(id),w:weights.get(id),terminal:id!==otherId&&!expandable[c].has(id)}))};
  });
  const aggregates=Array.from({length:3},()=>new Map()),outcomes={},counts={};
  for(const {i,r,z,distributions} of records){
   outcomes[r.outcome]=(outcomes[r.outcome]||0)+z;counts[r.outcome]=(counts[r.outcome]||0)+1;
   const fc=distributions.map((dist,c)=>{const result=new Map();for(const [id,w] of dist)add(result,folds[c].get(id),w);return result;});
   for(let c=0;c<3;c++)for(const [a,wa] of fc[c])for(const [b,wb] of fc[c+1]){
    const id=JSON.stringify([a,b]);if(!aggregates[c].has(id))aggregates[c].set(id,{a,b,w:0,outcome:{},group:{},profile:{}});
    const row=aggregates[c].get(id),w=z*wa*wb;row.w+=w;row.outcome[r.outcome]=(row.outcome[r.outcome]||0)+w;
    if(r.group!==null)row.group[r.group]=(row.group[r.group]||0)+w;
    if(attr){const key=assigned(i)??'__not_recorded__';row.profile[key]=(row.profile[key]||0)+w;}
   }
  }
  const positions=columns.map(col=>new Map(col.nodes.map((n,i)=>[n.id,i])));
  const links=aggregates.map((m,c)=>[...m.values()].sort((a,b)=>positions[c].get(a.a)-positions[c].get(b.a)||positions[c+1].get(a.b)-positions[c+1].get(b.b)));

  function finish(model) {
    model.columns = model.columns.map(col => ({...col, nodes: col.nodes.map(n => ({...n}))}));
    model.links = model.links.map(rows => rows.map(r => ({...r})));
    const restricted = subset === null ? records : records.filter(r => subset.includes(r.i));
    const allNodes = model.columns.flatMap(col => col.nodes);
    const allLinks = model.links.flat();
    for (const mark of [...allNodes, ...allLinks]) {
      mark.answers = 0;
      mark.outcomes = {};
      mark.members = [];
      if (subset !== null) {
        mark.w = 0;
        if (mark.a !== undefined) { mark.outcome = {}; mark.group = {}; mark.profile = {}; }
      }
    }
    for (const {i, r, z, distributions} of restricted) {
      const shares = distributions.map((dist, c) => {
        const weights = new Map();
        for (const [id, w] of dist) add(weights, folds[c].get(id), w);
        for (const node of model.columns[c].nodes) {
          const w = weights.get(node.id) || 0;
          if (!w) continue;
          node.answers++;
          node.members.push(i);
          node.outcomes[r.outcome] = (node.outcomes[r.outcome] || 0) + 1;
          if (subset !== null) node.w += z * w;
        }
        return weights;
      });
      model.links.forEach((rows, c) => rows.forEach(row => {
        const w = z * (shares[c].get(row.a) || 0) * (shares[c + 1].get(row.b) || 0);
        if (!w) return;
        row.answers++;
        row.members.push(i);
        row.outcomes[r.outcome] = (row.outcomes[r.outcome] || 0) + 1;
        if (subset !== null) {
          row.w += w;
          row.outcome[r.outcome] = (row.outcome[r.outcome] || 0) + w;
          if (r.group !== null) row.group[r.group] = (row.group[r.group] || 0) + w;
          if (attr) { const k = assigned(i) ?? '__not_recorded__'; row.profile[k] = (row.profile[k] || 0) + w; }
        }
      }));
    }
    if (subset !== null) {
      model.mass = restricted.reduce((sum, r) => sum + r.z, 0);
      model.answers = restricted.map(r => r.i);
    }
    return model;
  }
  // Top-level geometry and weights retain the already built, shared folding/order.
  if(!constrained){
   const topLinks=original.links.map((rows,c)=>rows.map(r=>({...r,profile:aggregates[c].get(JSON.stringify([r.a,r.b]))?.profile||{}})));
   return finish({mass:p.n,answers:records.map(r=>r.i),columns:original.columns,links:topLinks,outcomes,counts});
  }
  return finish({mass:records.reduce((s,r)=>s+r.z,0),answers:records.map(r=>r.i),columns,links,outcomes,counts});
 }
 function compare(a,b){return a<b?-1:a>b?1:0;}
 return {compute,constraints,starts,SEP,OTHER_PREFIX};
})();
