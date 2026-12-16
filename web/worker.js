// Browser inference for the project's TF-IDF/LR and six-block DistilBERT.
const F = Float32Array, cache = {};
async function load(name) {
  if (cache[name]) return cache[name];
  const get = async ext => {
    const r = await fetch(name + '.' + ext);
    if (!r.ok) throw Error(name + ' download: ' + r.status);
    return ext === 'bin' ? r.arrayBuffer() : r.json();
  };
  postMessage({loading:name});
  const [data, bin] = await Promise.all([get('json'), get('bin')]);
  if (name === 'lr') {
    data.W = new F(bin);
    if (data.W.length !== 150*data.idf.length) throw Error('Incomplete LR download');
  } else {
    for (const [key,[off,n,d]] of Object.entries(data.weights)) {
      const s=new F(bin,off,n);
      data.weights[key]=d ? {s,n,d,w:new Int8Array(bin,off+4*n,n*d)} : s;
    }
  }
  return cache[name]=data;
}
function linear(text,{vocab,idf,bias,W}) {
  const tokens=text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu)||[], counts=new Map();
  for (const word of tokens.concat(tokens.slice(1).map((w,i)=>tokens[i]+' '+w))) {
    const id=vocab[word];
    if (Number.isInteger(id)) counts.set(id,(counts.get(id)||0)+1);
  }
  const values=Array.from(counts,([i,n])=>[i,(1+Math.log(n))*idf[i]]);
  const norm=Math.sqrt(values.reduce((s,[,x])=>s+x*x,0))||1;
  const y=bias.slice();
  for(const [i,x] of values) for(let j=0;j<150;j++) y[j]+=x/norm*W[i*150+j];
  return y;
}
function tokenize(text,vocab){
  const ids=[101];
  const clean=text.toLowerCase().normalize('NFD').replace(/\p{Mn}/gu,'');
  for(const token of clean.match(/[\p{L}\p{N}]+|[^\s]/gu)||[]){
    const pieces=[];
    let a=0;
    while(a<token.length){
      let b=token.length, id;
      while(b>a){
        id=vocab[(a?'##':'')+token.slice(a,b)];
        if(Number.isInteger(id)) break;
        b--;
      }
      if(a===b || token.length>100){pieces.splice(0,pieces.length,100);break;}
      pieces.push(id); a=b;
    }
    ids.push(...pieces);
    if(ids.length>=63)break;
  }
  return ids.slice(0,63).concat(102);
}
function row({s,d,w},i){
  const x=new F(d);
  for(let j=0;j<d;j++) x[j]=s[i]*w[i*d+j];
  return x;
}
function dense(x,{n,d,w,s},bias){
  const out=new F(n);
  for(let i=0,off=0;i<n;i++){
    let sum=0;
    for(let j=0;j<d;j++)sum+=x[j]*w[off++];
    out[i]=sum*s[i]+bias[i];
  }
  return out;
}
function norm(x,res,g,b){
  let m=0,v=0;
  for(let i=0;i<x.length;i++){x[i]+=res[i];m+=x[i];}
  m/=x.length;
  for(let i=0;i<x.length;i++) v+=(x[i]-m)**2;
  const r=1/Math.sqrt(v/x.length+1e-12);
  for(let i=0;i<x.length;i++) x[i]=(x[i]-m)*r*g[i]+b[i];
  return x;
}
function softmax(x){
  const m=Math.max(...x), y=Array.from(x,z=>Math.exp(z-m)), s=y.reduce((a,b)=>a+b,0);
  return y.map(z=>z/s);
}
function attention(q,keys,vals){
  const y=new F(768);
  for(let start=0;start<768;start+=64){
    const probs=softmax(keys.map(k=>{
      let dot=0;
      for(let i=start;i<start+64;i++) dot+=q[i]*k[i];
      return dot/8;
    }));
    for(let t=0;t<vals.length;t++)
      for(let i=start;i<start+64;i++) y[i]+=probs[t]*vals[t][i];
  }
  return y;
}
function deep(text,{vocab,weights:w}){
  const proj=(x,p)=>dense(x,w[p+'.weight'],w[p+'.bias']);
  const ln=(x,r,p)=>norm(x,r,w[p+'.weight'],w[p+'.bias']);
  const e='distilbert.embeddings.';
  let h=tokenize(text,vocab).map((id,i)=>ln(row(w[e+'word_embeddings.weight'],id),
    row(w[e+'position_embeddings.weight'],i),e+'LayerNorm'));
  for(let l=0;l<6;l++){
    const p='distilbert.transformer.layer.'+l+'.',a=p+'attention.';
    const keys=h.map(x=>proj(x,a+'k_lin')), vals=h.map(x=>proj(x,a+'v_lin'));
    if(l===5)h=h.slice(0,1);
    h=h.map(x=>{
      const z=attention(proj(x,a+'q_lin'),keys,vals);
      const r=ln(proj(z,a+'out_lin'),x,p+'sa_layer_norm');
      const t=proj(r,p+'ffn.lin1');
      for(let j=0;j<t.length;j++){
        const v=t[j]; t[j]=.5*v*(1+Math.tanh(.7978845608*(v+.044715*v*v*v)));
      }
      return ln(proj(t,p+'ffn.lin2'),r,p+'output_layer_norm');
    });
  }
  return proj(proj(h[0],'pre_classifier').map(x=>Math.max(x,0)),'classifier');
}
async function predict(text,mode){
  let path=[],threshold=.269,scores;
  if(mode!=='deep'){
    const lr=await load('lr');
    scores=softmax(linear(text,lr));path.push('Logistic regression');
    if(mode==='adaptive')threshold=.773;
  }
  if(mode==='deep'||(mode==='adaptive'&&Math.max(...scores)<threshold)){
    const bert=await load('bert');
    scores=softmax(deep(text,bert));threshold=.844;path.push('DistilBERT');
  }
  const top=scores.map((p,i)=>({p,i})).sort((a,b)=>b.p-a.p).slice(0,3);
  return {path,threshold,top,accepted:top[0].p>=threshold};
}
self.onmessage=async ({data})=>{
  try {postMessage(await predict(data.text,data.mode));}
  catch(e){postMessage({error:String(e.message)});}
};
