"""Load preserved models once; perform stateless, single-request inference."""
from pathlib import Path
import json, logging, os, threading, time
import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
REJECTION = 'Sorry, I am not confident enough to process this request. Could you please rephrase it?'

def accepted(confidence, threshold):
    return confidence >= threshold

class ModelStore:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.models = {}
        self.errors = {}
        self.lock = threading.Lock()
        self.config = json.loads((self.root/'source_code/stage3_results/oos_thresholds.json').read_text())['models']
        self.responses = json.loads((ROOT/'application/responses.json').read_text())
        torch.set_num_threads(4)
        for name in ['distilbert', 'baseline']:
            try:
                cfg = self.config[name]
                directory = self.root/cfg['model_path']
                names = {int(k): v for k,v in json.loads((directory/'id2label.json').read_text()).items()}
                mapping = json.loads((directory/'label2id.json').read_text())
                assert set(names)==set(range(150)) and all(mapping[v]==k for k,v in names.items())
                assert set(names.values())==set(self.responses)
                if name == 'distilbert':
                    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
                    model = AutoModelForSequenceClassification.from_pretrained(directory, local_files_only=True).to('cpu').eval()
                    assert model.config.num_labels == 150 and model.config.id2label == names
                    bundle = dict(model=model, tokenizer=tokenizer)
                else:
                    model = joblib.load(directory/'classifier.joblib')
                    vectorizer = joblib.load(directory/'tfidf.joblib')
                    assert np.array_equal(model.classes_, np.arange(150))
                    bundle = dict(model=model, vectorizer=vectorizer)
                self.models[name] = dict(**bundle, names=names, threshold=float(cfg['threshold']))
            except Exception as exc:
                logging.exception('Could not load %s', name)
                self.errors[name] = f'{type(exc).__name__}: model files missing or incompatible. See server log and application/README.md.'

    def predict(self, text, name):
        if name not in self.models:
            raise LookupError(self.errors.get(name, 'Model unavailable.'))
        bundle = self.models[name]
        # Serialize inference to keep resource use predictable. Queue wait excluded.
        with self.lock:
            start = time.perf_counter()
            truncated = False
            with torch.inference_mode():
                if name == 'distilbert':
                    tok = bundle['tokenizer']
                    truncated = len(tok.encode(text, truncation=False)) > 64
                    inputs = tok(text, max_length=64, padding='max_length', truncation=True, return_tensors='pt')
                    prob = bundle['model'](**inputs).logits.softmax(-1)[0].cpu().numpy()
                else:
                    prob = bundle['model'].predict_proba(bundle['vectorizer'].transform([text]))[0]
            milliseconds = (time.perf_counter()-start)*1000
        if not np.isfinite(prob).all():
            raise RuntimeError('Model returned invalid probabilities.')
        top = np.argsort(-prob, kind='stable')[:3]
        intent = bundle['names'][int(top[0])]
        confidence = float(prob[top[0]])
        ok = accepted(confidence, bundle['threshold'])
        return dict(input_text=text, model=name, predicted_intent=intent,
                    top3=[dict(intent=bundle['names'][int(i)], probability=float(prob[i])) for i in top],
                    confidence=confidence, threshold=bundle['threshold'], status='Accepted' if ok else 'Rejected',
                    accepted=ok, reply=self.responses[intent] if ok else REJECTION,
                    inference_ms=milliseconds, device='cpu', truncated=truncated)
