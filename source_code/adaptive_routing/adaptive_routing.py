"""Offline routing experiment using the original validation and test splits."""
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
MODELS = Path(os.environ.get('INTENTBOT_MODEL_DIR', SOURCE.parent / 'local_models'))
if not MODELS.exists() and 'INTENTBOT_MODEL_DIR' not in os.environ:
    MODELS = SOURCE.parent.parent / 'local_models'
A, B, C = 'Baseline', 'DistilBERT', 'Adaptive'
FIXED = json.loads((SOURCE/'stage3_results/oos_thresholds.json').read_text())['models']
BASE, DEEP = (FIXED[k]['threshold'] for k in ('baseline','distilbert'))


def load(split):
    result = []
    for model in ('baseline','distilbert'):
        frames, probs = [], []
        for subset in (split, 'oos_'+split):
            folder = SOURCE/'stage2_results'/model
            frame = pd.read_csv(folder/f'{subset}_predictions.csv', keep_default_na=False)
            with np.load(folder/f'{subset}_probabilities.npz') as artifact:
                p = artifact['probabilities']
                assert np.array_equal(artifact['source_index'], frame.source_index)
                assert np.array_equal(artifact['class_ids'], np.arange(150))
            assert np.array_equal(p.argmax(1),frame.predicted_id)
            assert np.allclose(p.max(1),frame.confidence)
            frames.append(frame[['text','label_id','source_index']].assign(split=subset))
            probs.append(p)
        result.append((pd.concat(frames,ignore_index=True),np.concatenate(probs)))
    (frame,a),(other,b) = result
    assert frame.equals(other)
    assert (len(frame), int((frame.label_id>=0).sum())) == {'val':(3100,3000),'test':(5500,4500)}[split]
    return frame,a,b


def decision(prob, threshold):
    return prob.argmax(1),prob.max(1)>=threshold


def route(a,b,t):
    pred,ok = decision(b,DEEP)
    direct = np.zeros(len(a),dtype=bool) if t is None else a.max(1)>=t
    pred[direct] = a[direct].argmax(1)
    ok[direct] = True
    return pred,ok,~direct


def metrics(y,pred,ok,called):
    known = y>=0
    correct = pred==y
    tp = int((~known & ~ok).sum())
    precision = tp/max(1,int((~ok).sum()))
    recall = tp/int((~known).sum())
    return dict(accuracy=float(correct[known].mean()),
                macro_f1=float(f1_score(y[known],pred[known],labels=np.arange(150),average='macro',zero_division=0)),
                oos_precision=precision,oos_recall=recall,oos_f1=2*precision*recall/max(1e-30,precision+recall),
                id_acceptance=float(ok[known].mean()),id_false_rejection=float((~ok[known]).mean()),
                accepted_id_accuracy=float(correct[known & ok].mean()) if (known & ok).any() else None,
                id_correct_acceptance=float((correct & ok)[known].mean()),
                distilbert_routing_rate=float(called.mean()),distilbert_calls=int(called.sum()),
                oos_false_accepts=int((~known & ok).sum()))


def select():
    frame,a,b = load('val')
    y = frame.label_id.to_numpy()
    control = metrics(y,*route(a,b,None))
    rows = []
    for i in range(269,1001):
        t = i/1000
        row = metrics(y,*route(a,b,t))
        row.update(threshold=t,eligible=all(row[k]+0.010000000001>=control[k]
                   for k in ('id_correct_acceptance','oos_recall')))
        rows.append(row)
    eligible = [r for r in rows if r['eligible'] and r['distilbert_calls']<len(y)]
    best = min(eligible,key=lambda r:(r['distilbert_calls'],-r['threshold'])) if eligible else None
    config = dict(selected_threshold=best['threshold'] if best else None,
                  strategy='adaptive' if best else 'all_distilbert',validation_control=control,
                  selected_validation=best or control,tie_break='highest threshold among equal call counts',
                  baseline_oos_threshold=BASE,distilbert_oos_threshold=DEEP)
    save('routing_thresholds.json',config)
    pd.DataFrame(rows).to_csv(HERE/'validation_threshold_scan.csv',index=False)
    print(config,flush=True)
    return config


def benchmark(texts,t,expected):
    import joblib
    import torch
    from threadpoolctl import threadpool_limits
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    torch.set_num_threads(4)
    lr = joblib.load(MODELS/'baseline/classifier.joblib')
    tf = joblib.load(MODELS/'baseline/tfidf.joblib')
    tok = AutoTokenizer.from_pretrained(MODELS/'distilbert',local_files_only=True)
    bert = AutoModelForSequenceClassification.from_pretrained(MODELS/'distilbert',local_files_only=True).eval()

    def deep(batch):
        inputs = tok(batch,padding='max_length',truncation=True,max_length=64,return_tensors='pt')
        return bert(**inputs).logits.softmax(-1).numpy()

    def infer(batch,method):
        if method==B or (method==C and t is None):
            return (*decision(deep(batch),DEEP),np.ones(len(batch),bool))
        prob = lr.predict_proba(tf.transform(batch))
        if method==A:
            return (*decision(prob,BASE),np.zeros(len(batch),bool))
        pred,ok = decision(prob,t)
        called = ~ok
        if called.any():
            pred[called],ok[called] = decision(deep([batch[i] for i in np.flatnonzero(called)]),DEEP)
        return pred,ok,called

    def sweep(method):
        return [infer(texts[i:i+16],method) for i in range(0,len(texts),16)]

    times = {m:[] for m in (A,B,C)}
    with threadpool_limits(limits=4),torch.inference_mode():
        for m in times:
            for i in range(0,64,16):
                infer(texts[i:i+16],m)
        for repeat in range(3):
            order = [A,B,C]
            for m in order[repeat:]+order[:repeat]:
                start = perf_counter()
                outputs = sweep(m)
                times[m].append(perf_counter()-start)
                for j in range(3):
                    np.testing.assert_array_equal(np.concatenate([o[j] for o in outputs]),expected[m][j])
                print(m,repeat+1,times[m][-1],flush=True)
    return {m:dict(seconds=v,median_seconds=float(np.median(v))) for m,v in times.items()}


def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2)+'\n')


def evaluate():
    config = select()
    t = config['selected_threshold']
    frame,a,b = load('test')
    y = frame.label_id.to_numpy()
    groups = {A:(*decision(a,BASE),np.zeros(len(y),bool)), B:route(a,b,None), C:route(a,b,t)}
    scores = {m:metrics(y,*v) for m,v in groups.items()}
    labels = json.loads((SOURCE/'data/processed/id2label.json').read_text())
    frame['true_intent'] = [labels.get(str(i),'oos') for i in y]
    for (m,(p,ok,_)),key in zip(groups.items(),('baseline','distilbert','adaptive')):
        frame[key+'_prediction'] = [labels[str(i)] for i in p]
        frame[key+'_accepted'] = ok
    p,ok,called = groups[C]
    frame['distilbert_called'] = called
    frame['baseline_msp'],frame['distilbert_msp'] = a.max(1),b.max(1)
    frame.to_csv(HERE/'prediction_results.csv',index=False)
    examples = {}
    for name,mask in {
        'corrected_baseline_errors': called & (y>=0) & (a.argmax(1)!=y) & (p==y) & ok,
        'direct_high_confidence_errors': ~called & (y>=0) & (p!=y),
        'additional_oos_false_accepts_vs_distilbert': (y<0) & ok & ~groups[B][1],
    }.items():
        examples[name] = dict(count=int(mask.sum()),examples=frame[mask].head(5).to_dict('records'))
    timing = benchmark(frame.text.tolist(),t,groups)
    result = dict(threshold=config,metrics=scores,timing=timing,error_analysis=examples,
                  platform=platform.platform(),protocol='CPU; 4 threads; ID then OOS in original order; batch 16; compact fallback sub-batches; 4 warmup batches; 3 full repeats; rotated method order; excludes loading and disk I/O.')
    save('evaluation_results.json',result)
    return result


if __name__=='__main__':
    evaluate()
