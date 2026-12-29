// The Python renderer escapes all record text. This component transports only
// IDs and cursors. A listener is scoped to this mount and removed on teardown.
export default function ({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector('.ep-reader');
  const graph = () => document.querySelector('iframe[src*="flow_component"]');
  const active = root.dataset.scope === data.scope ? root.querySelectorAll('details[open][data-section]') : [];
  const expanded = new Set([...active].map(n=>n.dataset.section));
  root.innerHTML = data.html;
  root.dataset.scope = data.scope;
  root.querySelectorAll('[data-section]').forEach(n=>{
    if (expanded.has(n.dataset.section)) n.open = true;
  });
  function send(action, id='', origin='') {
    setTriggerValue('action', {scope:data.scope, action, id, origin});
  }
  function reveal(node) {
    if (!node) return;
    for(let p=node.parentElement;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;
    node.focus({preventScroll:true});
    node.scrollIntoView({block:'center', behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});
  }
  root.onclick = event => {
    const node = event.target.closest('[data-action], [data-flag], [data-answer]');
    if (!node || !root.contains(node)) return;
    event.preventDefault();
    if (node.hasAttribute('data-flag')) {
      graph()?.contentWindow.postMessage({type:'ep-focus-flag',scope:data.scope,key:node.dataset.flag},location.origin);
    } else if (node.hasAttribute('data-answer')) {
      send('read',node.dataset.answer,node.dataset.origin);
    } else send(node.dataset.action,node.dataset.id,node.dataset.origin);
  };
  const read = event => {
    if(event.source!==graph()?.contentWindow||event.data?.type!=='ep-read-answer'||event.data.scope!==data.scope)return;
    send('read',event.data.observationId,'graph');
  };
  window.addEventListener('message',read);
  if(data.target && root.dataset.lastTarget!==data.target) {
    root.dataset.lastTarget=data.target;
    requestAnimationFrame(()=>{
      if(!root.isConnected)return;
      if(data.target==='graph')return reveal(graph()?.contentDocument?.querySelector('[data-ep-read]'));
      if(data.target==='record')return reveal(root.querySelector('.ep-current summary'));
      if(data.target==='outside')return reveal(root.querySelector('[data-action="reveal"]'));
      reveal([...root.querySelectorAll('[data-origin]')].find(n=>n.dataset.origin===data.target));
    });
  } else if(!data.target) delete root.dataset.lastTarget;
  return ()=>window.removeEventListener('message',read);
}
