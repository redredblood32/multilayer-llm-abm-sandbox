'use strict';

// Aggregate frames contain exact conditional weights but no observation strands.
// Their mark IDs are resolved only against the job's revision and prior route.
function requestFrame(history, mode=view) {
  if (!root.frame || isCompare()) return;
  finishAnimation(false);
  clearHover();
  notice='Preparing the selected evidence…';
  updateNotice();
  send('setComponentValue',{dataType:'json',value:{
    id:root.id,scope:root.scope,frame:true,view:mode,zoom:history,seq:++eventSequence
  }});
}

function frameHeading(slot,p) {
  const trail=el('div','breadcrumb'), steps=p.frame.trail;
  const back=el('button','zoom-back','← Back');
  back.onclick=()=>goTo(steps.length-1);
  slot.append(back,trail);
  ['All answers',...steps.map(s=>s.label+' · '+s.count)].forEach((text,i)=>{
    const current=i===steps.length;
    const crumb=el(current?'span':'button','crumb',text);
    crumb.title=text;
    if (!current) crumb.onclick=()=>goTo(i);
    if (i) trail.append(el('span','crumb-separator','›'));
    trail.append(crumb);
  });
}

function frameModel(p) {
  const v=p.views[p.frame.mode];
  return {...v,answers:{length:p.frame.count},mass:p.frame.mass};
}
