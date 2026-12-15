"""Offline uncertainty comparison. Larger scores indicate OOS."""
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax, xlogy
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
DATA = SRC/'data/processed'
MODEL = Path(os.getenv('INTENTBOT_MODEL_DIR', SRC.parent.parent/'local_models'))/'distilbert'
CACHE = HERE/'.cache'
BATCH = 16
ORIGINAL = 'Original MSP'
METHODS = ['MSP','Margin','Entropy','Energy','Semantic','Hybrid']
FIXED = json.loads((SRC/'stage3_results/oos_thresholds.json').read_text())['models']['distilbert']['threshold']


def save(name, obj):
    (HERE/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def prepare():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(4)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    return torch, model, tokenizer


def forward(runtime, inputs, semantic):
    torch, model, _ = runtime
    with torch.inference_mode():
        if not semantic:
            return model(**inputs).logits.numpy(), None
        hidden = model.distilbert(**inputs).last_hidden_state
        logits = model.classifier(model.dropout(model.pre_classifier(hidden[:, 0]).relu()))
        mask = inputs['attention_mask'].unsqueeze(-1)
        pooled = (hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
        return logits.numpy(), torch.nn.functional.normalize(pooled,dim=1).numpy()


def load_frame(split):
    return pd.read_csv(DATA/f'{split}.csv',keep_default_na=False)


def extract(runtime, split, model_hash):
    torch, _, _ = runtime
    source = DATA/f'{split}_encoded.npz'
    key = hashlib.sha256(source.read_bytes()+model_hash.encode()).hexdigest()[:20]
    CACHE.mkdir(exist_ok=True)
    path = CACHE/f'{split}-{key}.npz'
    with np.load(source) as data:
        frame = load_frame(split)
        assert np.array_equal(frame.label_id,data['labels'])
        assert np.array_equal(frame.source_index,data['source_index'])
        if not path.exists():
            logits, vectors = [], []
            for i in range(0,len(frame),BATCH):
                inputs = {k:torch.as_tensor(data[k][i:i+BATCH],dtype=torch.long)
                          for k in ('input_ids','attention_mask')}
                z,e = forward(runtime,inputs,True)
                logits.append(z)
                vectors.append(e)
            temp = path.with_suffix('.tmp')
            with temp.open('wb') as handle:
                np.savez(handle,logits=np.concatenate(logits),vectors=np.concatenate(vectors))
            temp.replace(path)
            print('Cached',split,len(frame),flush=True)
    with np.load(path) as stored:
        return frame,stored['logits'],stored['vectors']


def combined(runtime, split, key):
    id_data, oos_data = [extract(runtime,s,key) for s in (split,'oos_'+split)]
    frame = pd.concat([part[0] for part in (id_data,oos_data)],ignore_index=True)
    for name, part in zip((split,'oos_'+split),(id_data,oos_data)):
        pred = pd.read_csv(SRC/f'stage2_results/distilbert/{name}_predictions.csv')
        assert np.array_equal(pred.predicted_id,part[1].argmax(1))
        np.testing.assert_allclose(pred.confidence,softmax(part[1],axis=1).max(1),atol=2e-5)
    return frame,np.concatenate([id_data[1],oos_data[1]]),np.concatenate([id_data[2],oos_data[2]])


def score(name,z,e,means,hybrid=None):
    if name=='Energy':
        return -logsumexp(z,axis=1)
    if name=='Semantic':
        # The dot product with the mean of unit vectors equals mean cosine.
        return 1-np.einsum('ij,ij->i',e,means[z.argmax(1)])
    if name=='Hybrid':
        m, s = [score(k,z,e,means) for k in ('MSP','Semantic')]
        w = hybrid['msp_weight']
        return w*(m-hybrid['mean'][0])/hybrid['std'][0]+(1-w)*(s-hybrid['mean'][1])/hybrid['std'][1]
    p = softmax(z,axis=1)
    if name=='Entropy':
        return -xlogy(p,p).sum(1)/np.log(p.shape[1])
    if name=='Margin':
        top = np.partition(p,-2,axis=1)[:,-2:]
        return 1-(top[:,1]-top[:,0])
    return 1-p.max(1)


def choose(y,s):
    # Reject scores >= cutoff. ROC evaluates all distinct observed cutoffs.
    s = s.astype(float)
    fpr,tpr,cuts = roc_curve(y,s,drop_intermediate=False)
    best = (1-fpr+tpr)/2
    eligible = np.flatnonzero(np.isclose(best,best.max(),atol=1e-12,rtol=0))
    i = eligible[-1]  # Tie: higher OOS recall (lower cutoff).
    return float(cuts[i]) if np.isfinite(cuts[i]) else float(s.max()+1),float(best[i])


def fit(y,z,e,means):
    scores = {m:score(m,z,e,means) for m in METHODS[:-1]}
    raw = np.stack([scores['MSP'],scores['Semantic']],axis=1)
    params = {'mean':raw.mean(0).tolist(),'std':raw.std(0).tolist()}
    candidates = []
    for weight in np.linspace(0,1,21):
        hp = dict(params,msp_weight=float(weight))
        cutoff,ba = choose(y,score('Hybrid',z,e,means,hp))
        candidates.append((ba,float(weight),cutoff))
    ba,w,t = max(candidates)
    rules = {m:dict(zip(('threshold','validation_balanced_accuracy'),choose(y,s))) for m,s in scores.items()}
    rules['Hybrid'] = dict(threshold=t,validation_balanced_accuracy=ba)
    best = max(METHODS,key=lambda m:round(rules[m]['validation_balanced_accuracy'],12))
    return dict(rules=rules,hybrid=dict(params,msp_weight=w),best_method=best,
                energy_temperature=1,original_msp_threshold=FIXED,
                hybrid_search={'msp_weights':[i/20 for i in range(21)],'thresholds':'all distinct validation scores plus reject none',
                               'weight_tie':'larger MSP weight','method_tie':'first in A–F order'})


def metrics(y,correct,accepted,s):
    id_a = accepted[~y]
    recall = (~accepted[y]).mean()
    precision = (~accepted & y).sum()/max(1,(~accepted).sum())
    return dict(auroc=float(roc_auc_score(y,s)),precision=float(precision),recall=float(recall),
                f1=float(2*precision*recall/max(precision+recall,1e-30)),
                id_acceptance=float(id_a.mean()),id_false_rejection=float(1-id_a.mean()),
                accepted_id_accuracy=float(correct[~y][id_a].mean()) if id_a.any() else None,
                id_correct_acceptance=float((correct[~y]&id_a).mean()),
                balanced_accuracy=float((id_a.mean()+recall)/2))


def stratified(rng, y):
    return np.concatenate([rng.choice(i,len(i),replace=True) for i in
                           (np.flatnonzero(~y),np.flatnonzero(y))])


def stability(y,z,e,means):
    rng = np.random.default_rng(42)
    thresholds = {m:[] for m in METHODS}
    weights = []
    winners = {m:0 for m in METHODS}
    for _ in range(300):
        i = stratified(rng,y)
        cfg = fit(y[i],z[i],e[i],means)
        winners[cfg['best_method']] += 1
        weights.append(cfg['hybrid']['msp_weight'])
        for m in METHODS:
            thresholds[m].append(cfg['rules'][m]['threshold'])
    interval = lambda v:np.percentile(v,[2.5,50,97.5]).tolist()
    return dict(replicates=300,threshold_percentiles={m:interval(v) for m,v in thresholds.items()},
                hybrid_weight_percentiles=interval(weights),winner_counts=winners)


def intervals(y, correct, scores, decisions):
    rng = np.random.default_rng(43)
    keys = ('auroc','recall','balanced_accuracy','id_correct_acceptance','f1')
    deltas = {m:{k:[] for k in keys} for m in METHODS}
    for _ in range(1000):
        i = stratified(rng,y)
        base = metrics(y[i],correct[i],decisions[ORIGINAL][i],scores[ORIGINAL][i])
        for m in METHODS:
            row = metrics(y[i],correct[i],decisions[m][i],scores[m][i])
            for k in keys:
                deltas[m][k].append(row[k]-base[k])
    return {m:{k:np.percentile(v,[2.5,97.5]).tolist() for k,v in cols.items()}
            for m,cols in deltas.items()}


def benchmark(runtime, frame, means, cfg, decisions):
    from threadpoolctl import threadpool_limits
    _,_,tokenizer = runtime
    rng = np.random.default_rng(44)
    y = frame.label_id.to_numpy()<0
    indices = np.sort(np.concatenate([rng.choice(np.flatnonzero(y==flag),n,replace=False)
                                      for flag,n in [(False,450),(True,100)]]))
    texts = frame.text.iloc[indices].tolist()

    def run(batch, method):
        inputs = tokenizer(batch,padding='max_length',truncation=True,max_length=64,return_tensors='pt')
        logits, vectors = forward(runtime,inputs,method in ('Semantic','Hybrid'))
        if method==ORIGINAL:
            return softmax(logits,axis=1).max(1)>=FIXED
        values=score(method,logits,vectors,means,cfg['hybrid'])
        return values<cfg['rules'][method]['threshold']

    methods = [ORIGINAL,*METHODS]
    times = {m:[] for m in methods}
    with threadpool_limits(limits=4):
        for m in methods:
            run(texts[:BATCH],m)
        for j in range(3):
            for m in methods[j:]+methods[:j]:
                start = perf_counter()
                output = [run(texts[i:i+BATCH],m) for i in range(0,len(texts),BATCH)]
                times[m].append(perf_counter()-start)
                np.testing.assert_array_equal(np.concatenate(output),decisions[m][indices])
    return {m:dict(seconds=v,median_seconds=float(np.median(v))) for m,v in times.items()}


def evaluate():
    runtime = prepare()
    key = hashlib.sha256(b''.join(bytes.fromhex(hashlib.sha256((MODEL/n).read_bytes()).hexdigest())
                                  for n in ('model.safetensors','config.json'))).hexdigest()
    train,_,vectors = extract(runtime,'train',key)
    assert len(train)==15000 and set(train.label_id)==set(range(150))
    assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5)
    means = np.stack([vectors[train.label_id==i].mean(0) for i in range(150)])
    val,z,e = combined(runtime,'val',key)
    vy = val.label_id.to_numpy()<0
    assert (len(vy),vy.sum())==(3100,100)
    cfg=fit(vy,z,e,means)
    cfg['model_fingerprint']=key
    save('thresholds.json',cfg)
    print('Frozen:',cfg,flush=True)
    frame,z,e=combined(runtime,'test',key)
    y=frame.label_id.to_numpy()<0
    assert (len(y),y.sum())==(5500,1000)
    pred=z.argmax(1)
    correct=pred==frame.label_id.to_numpy()
    scores={m:score(m,z,e,means,cfg['hybrid']) for m in METHODS}
    scores[ORIGINAL]=scores['MSP']
    accepted={m:scores[m]<cfg['rules'][m]['threshold'] for m in METHODS}
    accepted[ORIGINAL]=softmax(z,axis=1).max(1)>=FIXED
    results={m:metrics(y,correct,accepted[m],scores[m]) for m in [ORIGINAL,*METHODS]}
    adaptive=pd.read_csv(SRC/'adaptive_routing/prediction_results.csv',keep_default_na=False)
    for col in ('split','source_index','text','label_id'):
        assert np.array_equal(frame[col],adaptive[col])
    assert np.array_equal(adaptive.distilbert_accepted,accepted[ORIGINAL])
    frame['predicted_id']=pred
    frame['adaptive_distilbert_called']=adaptive.distilbert_called
    frame['adaptive_accepted']=adaptive.adaptive_accepted
    for m in [ORIGINAL,*METHODS]:
        frame[m+'_score']=scores[m]
        frame[m+'_accepted']=accepted[m]
    frame.to_csv(HERE/'predictions.csv',index=False)
    original=y & accepted[ORIGINAL]
    routed=y & adaptive.adaptive_accepted.to_numpy() & adaptive.distilbert_called.to_numpy()
    direct=y & adaptive.adaptive_accepted.to_numpy() & ~adaptive.distilbert_called.to_numpy()
    assert (original.sum(),(routed|direct).sum())==(97,103)
    failures={}
    for m in METHODS:
        recovered=original & ~accepted[m]
        new=y & ~original & accepted[m]
        failures[m]=dict(recovered_original=int(recovered.sum()),new_oos_accepts=int(new.sum()),
                         recovered_routed=int((routed & ~accepted[m]).sum()),
                         routed_policy_oos_accepts=int((direct | (y & adaptive.distilbert_called.to_numpy() & accepted[m])).sum()),
                         recovered_examples=frame.loc[recovered,'text'].head(4).tolist(),
                         new_examples=frame.loc[new,'text'].head(4).tolist())
    print('Benchmarking 550 shared inputs',flush=True)
    timing=benchmark(runtime,frame,means,cfg,accepted)
    print('Bootstrap',flush=True)
    _,vz,ve=combined(runtime,'val',key)
    stats=dict(metrics=results,timing=timing,platform=platform.platform(),cpu_threads=4,batch_size=BATCH,
               timing_protocol='450 ID + 100 OOS seeded test subset; original order; warmup; 3 rotated runs; raw text to rejection; model/reference loading excluded',
               validation_stability=stability(vy,vz,ve,means),test_paired_ci95=intervals(y,correct,scores,accepted),
               error_analysis=failures,adaptive_direct_oos_accepts=int(direct.sum()),
               adaptive_routed_oos_accepts=int(routed.sum()),adaptive_direct_examples=frame.loc[direct,'text'].head(4).tolist())
    save('evaluation_results.json',stats)
    return stats


if __name__=='__main__':
    evaluate()
