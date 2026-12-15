"""Same CPU, four threads, batch 16, raw text to probabilities, 1 warmup, 3 runs."""
import time
import joblib, torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from threadpoolctl import threadpool_limits
from stage2_common import *
def run():
    torch.set_num_threads(4);texts=frame('test').text.tolist(); results={}
    for name in ['baseline','distilbert']:
        folder=ROOT/'local_models'/name
        if name=='baseline':
            model=joblib.load(folder/'classifier.joblib');tok=joblib.load(folder/'tfidf.joblib')
            def predict(batch):return model.predict_proba(tok.transform(batch))
        else:
            if not (folder/'config.json').exists():continue
            model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True).to('cpu').eval()
            tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
            def predict(batch):
                with torch.no_grad():return model(**tok(batch,padding='max_length',max_length=64,truncation=True,return_tensors='pt')).logits.softmax(-1).numpy()
        with threadpool_limits(limits=4):
            predict(texts[:16]);times=[]
            for repeat in range(3):
                t=time.perf_counter()
                for i in range(0,len(texts),16):predict(texts[i:i+16])
                times.append(time.perf_counter()-t)
        results[name]=dict(seconds=times,median_seconds=float(np.median(times)),milliseconds_per_sample=float(np.median(times)*1000/len(texts)))
        write_json(ROOT/'source_code/stage2_results/inference_benchmark.json',dict(protocol='CPU, 4 threads, batch 16, raw text through probabilities, 4500 official test rows, one 16-row warmup, 3 repeats; excludes disk loading',environment=environment(),results=results))
    return results
if __name__=='__main__':print(run())
