"""Validate exported metrics, labels, probabilities, and Stage 1 preservation."""
import hashlib
import joblib
from stage2_common import *
def run():
    old=json.loads((ROOT/'source_code/stage2_results/stage1_hashes.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in old.items())
    checks={'stage1_unchanged_files':len(old),'models':{}}
    for tag in ['baseline','distilbert']:
        folder=ROOT/'source_code/stage2_results'/tag
        result=json.loads((folder/'metrics.json').read_text())
        for split in ['val','test','oos_val','oos_test']:
            data=frame(split);pred=pd.read_csv(folder/f'{split}_predictions.csv',keep_default_na=False)
            arrays=np.load(folder/f'{split}_probabilities.npz');prob=arrays['probabilities']
            assert len(pred)==len(data) and np.array_equal(pred.source_index,data.source_index)
            assert pred.text.tolist()==data.text.tolist() and np.array_equal(pred.label_id,data.label_id)
            assert np.array_equal(arrays['class_ids'],np.arange(150))
            assert np.array_equal(pred.predicted_id,prob.argmax(1))
            assert np.allclose(pred.confidence,prob.max(1)) and np.allclose(prob.sum(1),1,atol=1e-5)
            if not split.startswith('oos'):
                recomputed=metrics(data.label_id,prob.argmax(1))
                assert all(np.isclose(v,result['evaluation'][split]['metrics'][k]) for k,v in recomputed.items())
        model_dir=ROOT/'local_models'/tag
        assert json.loads((model_dir/'label2id.json').read_text())==mappings()[0]
        assert size_bytes(model_dir)==result['model_bytes']
        checks['models'][tag]='metrics, row alignment, probabilities, mappings and size verified'
    baseline=joblib.load(ROOT/'local_models/baseline/classifier.joblib');vector=joblib.load(ROOT/'local_models/baseline/tfidf.joblib')
    saved=np.load(ROOT/'source_code/stage2_results/baseline/test_probabilities.npz')['probabilities']
    assert np.allclose(baseline.predict_proba(vector.transform(frame('test').text[:16])),saved[:16])
    history=pd.read_csv(ROOT/'source_code/stage2_results/distilbert/training_history.csv')
    assert len(history)==3 and np.isfinite(history.select_dtypes('number')).all().all()
    write_json(ROOT/'source_code/stage2_results/verification.json',checks);print(checks)
if __name__=='__main__':run()
