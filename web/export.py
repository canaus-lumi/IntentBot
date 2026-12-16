"""Build the static Space from verified IntentBot weights. No training or API keys."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launch_intentbot import models

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def export(out):
    models()
    out.mkdir(exist_ok=True, parents=True)
    base = ROOT/"local_models"/"baseline"
    bert = ROOT/"local_models"/"distilbert"
    vectorizer = joblib.load(base/"tfidf.joblib")
    lr = joblib.load(base/"classifier.joblib")
    names = read(base/"id2label.json")
    assert names == read(bert/"id2label.json") and list(lr.classes_) == list(range(150))
    labels = [names[str(i)] for i in range(150)]
    app = ROOT/"application"
    examples = next(ast.literal_eval(n.value) for n in ast.parse((app/"chat_ui.py").read_text(encoding="utf8")).body
                    if isinstance(n, ast.Assign) and getattr(n.targets[0],"id","")=="EXAMPLES")
    registry = read(app/"intent_registry.json")["intents"]
    info = dict(labels=labels, examples=examples, replies=read(app/"responses.json"),
                services={k:[v["response_type"], v["service_name"], v["domain"], v["examples"][0]]
                          for k,v in registry.items()})
    def dump(name, obj):
        (out/name).write_text(json.dumps(obj, separators=(",",":")),encoding="utf8")
    dump("info.json", info)
    dump("lr.json", dict(vocab={k:int(v) for k,v in vectorizer.vocabulary_.items()},
                         idf=vectorizer.idf_.tolist(), bias=lr.intercept_.tolist()))
    lr.coef_.T.astype("<f4").tofile(out/"lr.bin")
    tensors=load_file(bert/"model.safetensors")
    meta={}
    with (out/"bert.bin").open("wb") as stream:
        for name, tensor in tensors.items():
            if "position_embeddings" in name:
                tensor=tensor[:64]
            offset=stream.tell()
            if tensor.ndim==2:
                scale=np.maximum(abs(tensor).max(axis=1)/127,1e-12)
                scale.astype("<f4").tofile(stream)
                np.rint(tensor/scale[:,None]).astype("i1").tofile(stream)
            else:
                tensor.astype("<f4").tofile(stream)
            meta[name]=[offset,*tensor.shape]
    dump("bert.json",dict(weights=meta, vocab=read(bert/"tokenizer.json")["model"]["vocab"]))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    export(args.output)
    for name in ("index.html","worker.js","app.js","README.md"):
        shutil.copyfile(ROOT/"web"/name,args.output/name)
