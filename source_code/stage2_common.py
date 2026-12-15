"""Shared, transparent evaluation and provenance helpers."""
from pathlib import Path
import json, time, platform, importlib.metadata
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'source_code/data/processed'
def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2))
def mappings():
    return json.loads((DATA/'label2id.json').read_text()), json.loads((DATA/'id2label.json').read_text())
def frame(split):
    data = pd.read_csv(DATA/f'{split}.csv', keep_default_na=False)
    expected = {'train':15000,'val':3000,'test':4500,'oos_val':100,'oos_test':1000}
    assert len(data) == expected[split]
    if not split.startswith('oos'): assert data.label_id.between(0,149).all()
    return data

def metrics(y, pred):
    p,r,f,_ = precision_recall_fscore_support(y,pred,labels=np.arange(150),average='macro',zero_division=0)
    return dict(accuracy=float(accuracy_score(y,pred)), macro_precision=float(p),macro_recall=float(r),macro_f1=float(f))
def export_predictions(out,split,data,prob):
    assert prob.shape == (len(data),150)
    assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-5)
    _, names = mappings(); pred=prob.argmax(1)
    result=data[['source_index','text','intent','label_id']].copy()
    result['predicted_id']=pred
    result['predicted_intent']=[names[str(i)] for i in pred]
    result['confidence']=prob.max(1)
    result.to_csv(out/f'{split}_predictions.csv',index=False)
    np.savez_compressed(out/f'{split}_probabilities.npz', probabilities=prob, class_ids=np.arange(150),source_index=data.source_index.to_numpy())
    return metrics(data.label_id,pred) if not split.startswith('oos') else None

def size_bytes(folder): return sum(p.stat().st_size for p in Path(folder).rglob('*') if p.is_file())
def environment():
    import psutil, torch
    packages={p:importlib.metadata.version(p) for p in ['torch','transformers','scikit-learn','pandas','numpy']}
    return dict(platform=platform.platform(),processor=platform.processor(),machine=platform.machine(),python=platform.python_version(),packages=packages,memory_total=psutil.virtual_memory().total,memory_available=psutil.virtual_memory().available,cuda=torch.cuda.is_available(),mps_built=torch.backends.mps.is_built(),mps_available=torch.backends.mps.is_available())
