const $=id=>document.getElementById(id);
const make=(tag,text,cls='')=>{const e=document.createElement(tag);e.textContent=text;e.className=cls;return e};
const worker=new Worker('worker.js'), list=new Map(), percent=v=>(v*100).toFixed(2)+'%';
let info,busy=false,pending,start;
function examples(){
  const [hint,items]=info.examples[$('group').value];
  $('hint').textContent=$('group').value==='Language'?'Try a template reply. For AI generation use the full app.':hint;
  $('examples').replaceChildren(...items.map(text=>{
    const b=make('button',text);b.onclick=()=>send(text);return b;
  }));
}
function show(text,meta,user=false){
  $('welcome')?.remove();
  const bubble=make('div',text,'msg'+(user?' user':''));
  if(meta)bubble.append(make('small',meta));
  $('thread').append(bubble);
  $('thread').scrollTop=$('thread').scrollHeight;
}
function calc(text){
  const expr=text.toLowerCase().replace(/^(what is|calculate|compute|how much is)\s+/,'').replace(/[?!.]+$/,'')
    .replace(/divided by|÷/g,'/').replace(/multiplied by|times|×|x/g,'*').replace(/plus/g,'+').replace(/minus/g,'-');
  const m=expr.match(/^\s*(-?\d+(?:\.\d+)?)\s*([-+/*])\s*(-?\d+(?:\.\d+)?)\s*$/);
  if(!m)return 'Try a two-number expression such as 24 / 3.';
  const a=+m[1],b=+m[3],value={'+':a+b,'-':a-b,'*':a*b,'/':a/b}[m[2]];
  return Number.isFinite(value)?String(+value.toPrecision(12)):'The result is undefined.';
}
function reply(label,text){
  const [type,name]=info.services[label];
  if(type==='service_card')return [name+' is not connected. No action was taken.','Service card'];
  if(type==='llm')return [info.replies[label],'Template reply'];
  if(label==='calculator')return [calc(text),'Calculator'];
  if(label==='time'){
    const city=text.toLowerCase().match(/\b(?:in|for|at)\s+(.+?)[?!.]*$/)?.[1];
    const zones={'london':'Europe/London','paris':'Europe/Paris','new york':'America/New_York',
      'tokyo':'Asia/Tokyo','hong kong':'Asia/Hong_Kong','utc':'UTC','singapore':'Asia/Singapore'};
    const zone=city?zones[city]:'Asia/Hong_Kong';
    return zone?[new Date().toLocaleString('en-GB',{timeZone:zone}),zone]:['Try London, Tokyo, Singapore, Paris, New York, UTC or Hong Kong.','Time zones'];
  }
  if(label==='shopping_list_update'){
    const m=text.match(/^(?:please )?(add|put|remove|delete) ([\w '\-]{1,80}?) (to|on|from|off) (?:my |the )?shopping list[.!?]*$/i);
    if(!m||/\b(and|or|then|all|everything)\b/i.test(m[2])||/add|put/i.test(m[1])!==/to|on/i.test(m[3]))
      return ['Please name one item, such as “Add milk to my shopping list.”','Shopping list'];
    const item=m[2].trim(),key=item.toLowerCase();
    if(/add|put/i.test(m[1]))list.set(key,item);else list.delete(key);
  }
  return [list.size?'Your list: '+[...list.values()].join(', '):'Your shopping list is empty.','Shopping list · this chat'];
}
function inspect(r){
  const name=i=>info.labels[i].replaceAll('_',' '),node=$('inspect'),first=r.top[0];
  node.replaceChildren(make('strong',r.accepted?name(first.i):'Out of scope'),make('span',r.accepted?'Accepted':'Rejected','tag'),
    make('p',r.path.join(' → ')),make('p','Threshold '+percent(r.threshold)),make('hr',''),make('h3','Top candidates'));
  for(const {i,p} of r.top){
    const row=make('div','','row'),bar=make('progress','');
    row.append(make('span',name(i)),make('b',percent(p)));
    bar.max=1;bar.value=p;node.append(row,bar);
  }
}
function lock(value){
  busy=value;
  for(const el of document.querySelectorAll('button,select'))el.disabled=value;
}
function send(value){
  const text=value.trim();if(!info||!text||busy)return;
  lock(true);pending=text;start=performance.now();$('text').value='';
  show(text,'',true);$('status').textContent='Classifying…';
  worker.postMessage({text,mode:$('mode').value});
}
function fail(reason){
  lock(false);$('status').textContent='Could not load the model. Retry or reload the page.';
  show('Connection problem: '+reason,'No prediction');
}
worker.onerror=()=>fail('Model worker unavailable.');
worker.onmessage=({data:r})=>{
  if(r.loading){$('status').textContent='Loading '+(r.loading==='lr'?'LR · 20 MB':'DistilBERT · 68 MB')+'…';return;}
  if(r.error){fail(r.error);return;}
  inspect(r);
  const [answer,type]=r.accepted?reply(info.labels[r.top[0].i],pending):
    ['I’m not confident enough to process that request. Could you rephrase it?','Rejected'];
  show(answer,type+' · '+percent(r.top[0].p)+' confidence');
  $('status').textContent='Browser time including any download · '+Math.round(performance.now()-start)+' ms';
  lock(false);$('text').focus({preventScroll:true});
};
$('group').onchange=examples;
$('new').onclick=()=>{list.clear();$('thread').replaceChildren();$('inspect').replaceChildren();$('status').textContent='New chat · shopping list cleared';$('text').value='';$('text').focus()};
$('try').onclick=()=>send($('try').textContent);
document.querySelector('form').onsubmit=e=>{e.preventDefault();send($('text').value)};
lock(true);
fetch('info.json').then(r=>r.json()).then(data=>{
  info=data;for(const name of Object.keys(data.examples))$('group').add(new Option(name,name));
  examples();lock(false);$('status').textContent='Ready · messages stay in this tab';
}).catch(()=>{$('status').textContent='Prompt library unavailable. Refresh to retry.'});
