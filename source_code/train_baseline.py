"""TF-IDF is fitted on train only; C selected by validation macro F1."""
import time, shutil, warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from stage2_common import *

def run():
    out=ROOT/'source_code/stage2_results/baseline'; model_dir=ROOT/'local_models/baseline'
    if (out/'metrics.json').exists(): raise FileExistsError('Completed run exists; archive it before rerunning.')
    out.mkdir(parents=True,exist_ok=True); model_dir.mkdir(parents=True,exist_ok=True)
    train,val=frame('train'),frame('val'); start=time.perf_counter()
    vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
    x=vectorizer.fit_transform(train.text); xv=vectorizer.transform(val.text)
    vector_seconds=time.perf_counter()-start
    trials=[]; best=None; best_score=-1
    with threadpool_limits(limits=4):
        for c in [1.0,4.0]:
            model=LogisticRegression(C=c,max_iter=1000,solver='lbfgs',random_state=42)
            t=time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always'); model.fit(x,train.label_id)
            elapsed=time.perf_counter()-t
            score=metrics(val.label_id,model.predict(xv))
            trial=dict(C=c,fit_seconds=elapsed,iterations=model.n_iter_.tolist(),warnings=[str(w.message) for w in caught],**score)
            trials.append(trial); print(trial,flush=True)
            if score['macro_f1']>best_score: best,best_score=model,score['macro_f1']; selected_fit=elapsed
        assert np.array_equal(best.classes_,np.arange(150))
        joblib.dump(best,model_dir/'classifier.joblib');joblib.dump(vectorizer,model_dir/'tfidf.joblib')
        for name in ['label2id.json','id2label.json']:shutil.copy2(DATA/name,model_dir/name)
        scores={}
        for split in ['val','test','oos_val','oos_test']:
            data=frame(split);t=time.perf_counter();prob=best.predict_proba(vectorizer.transform(data.text));seconds=time.perf_counter()-t
            scores[split]={'metrics':export_predictions(out,split,data,prob),'inference_seconds':seconds}
    result=dict(model='TF-IDF + Logistic Regression',selected_C=best.C,vectorizer_fit_seconds=vector_seconds,selected_model_fit_seconds=selected_fit,total_training_search_seconds=vector_seconds+sum(t['fit_seconds'] for t in trials),trials=trials,evaluation=scores,model_bytes=size_bytes(model_dir))
    write_json(out/'metrics.json',result);return result
if __name__=='__main__':run()
