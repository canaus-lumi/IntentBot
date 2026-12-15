"""Run smoke first, then a fresh full fine-tuning run. No OOS training."""
import argparse, random, time, shutil, traceback
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from stage2_common import *

MODEL_ID='distilbert/distilbert-base-uncased'
REVISION='12040accade4e8a0f71eabdb258fecc2e7e948be'
def sync(device):
    if device=='cuda':torch.cuda.synchronize()
    if device=='mps':torch.mps.synchronize()
def run(args):
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4)
    device=args.device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    tag='distilbert_smoke' if args.smoke else 'distilbert'
    out=ROOT/'source_code/stage2_results'/tag; dest=ROOT/'local_models'/tag
    if (out/'metrics.json').exists():raise FileExistsError('Completed run exists; archive before rerunning.')
    out.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    settings=dict(model_id=MODEL_ID,revision=REVISION,device=device,seed=42,num_labels=150,max_length=64,batch_size=16,epochs=1 if args.smoke else 3,learning_rate=2e-5,optimizer='AdamW',weight_decay=0.01,loss='CrossEntropyLoss',smoke=args.smoke,source=args.model_source or MODEL_ID)
    write_json(out/'settings.json',settings);write_json(out/'environment.json',environment())
    label2id,id2label=mappings();id2label={int(k):v for k,v in id2label.items()}
    tokenizer=AutoTokenizer.from_pretrained(DATA/'tokenizer',local_files_only=True)
    source=args.model_source or MODEL_ID
    kwargs={} if args.model_source else {'revision':REVISION}
    model=AutoModelForSequenceClassification.from_pretrained(source,num_labels=150,id2label=id2label,label2id=label2id,**kwargs).to(device)
    assert model.config.vocab_size==len(tokenizer)==30522
    for split in ['train','val']:
        data=frame(split); old=np.load(DATA/f'{split}_encoded.npz')
        check=tokenizer(data.text.head(8).tolist(),max_length=64,padding='max_length',truncation=True,return_tensors='np')
        assert np.array_equal(check['input_ids'],old['input_ids'][:8])
    def loader(split,shuffle=False):
        a=np.load(DATA/f'{split}_encoded.npz'); n=min(64,len(a['labels'])) if args.smoke else len(a['labels'])
        tensors=[torch.tensor(a[k][:n],dtype=torch.long) for k in ['input_ids','attention_mask','labels']]
        return DataLoader(TensorDataset(*tensors),batch_size=16,shuffle=shuffle,generator=torch.Generator().manual_seed(42))
    loss_fn=torch.nn.CrossEntropyLoss();optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=0.01)
    def evaluate(split):
        model.eval();probs=[];total=0;count=0
        with torch.no_grad():
            for ids,mask,y in loader(split):
                logits=model(input_ids=ids.to(device),attention_mask=mask.to(device)).logits
                if not split.startswith('oos'):total+=loss_fn(logits,y.to(device)).item()*len(y)
                probs.append(logits.softmax(-1).cpu().numpy());count+=len(y)
        return np.concatenate(probs),total/count
    history=[];best=-1;training_start=time.perf_counter();fit_seconds=0
    for epoch in range(settings['epochs']):
        model.train();total=0;count=0;sync(device);t=time.perf_counter()
        for step,(ids,mask,y) in enumerate(loader('train',True)):
            optimizer.zero_grad(set_to_none=True)
            logits=model(input_ids=ids.to(device),attention_mask=mask.to(device)).logits
            loss=loss_fn(logits,y.to(device));assert torch.isfinite(loss)
            loss.backward();optimizer.step();total+=loss.item()*len(y);count+=len(y)
            if step%100==0: print(f'epoch={epoch+1} step={step} loss={loss.item():.6f}',flush=True)
        sync(device);seconds=time.perf_counter()-t;fit_seconds+=seconds
        prob,vloss=evaluate('val');score=metrics(frame('val').label_id.iloc[:len(prob)],prob.argmax(1))
        row=dict(epoch=epoch+1,training_loss=total/count,validation_loss=vloss,training_seconds=seconds,**{'validation_'+k:v for k,v in score.items()})
        history.append(row);pd.DataFrame(history).to_csv(out/'training_history.csv',index=False);print(row,flush=True)
        if score['macro_f1']>best:
            best=score['macro_f1'];best_epoch=epoch+1;model.save_pretrained(dest);tokenizer.save_pretrained(dest)
            for name in ['label2id.json','id2label.json']:shutil.copy2(DATA/name,dest/name)
    elapsed=time.perf_counter()-training_start
    del optimizer,model
    model=AutoModelForSequenceClassification.from_pretrained(dest,local_files_only=True).to(device)
    result=dict(smoke=args.smoke,training_fit_seconds=fit_seconds,training_validation_checkpoint_seconds=elapsed,best_epoch=best_epoch,history=history,model_bytes=size_bytes(dest),evaluation={})
    if args.smoke:
        prob,_=evaluate('val');assert prob.shape==(64,150);result['save_reload_passed']=True
    else:
        for split in ['val','test','oos_val','oos_test']:
            sync(device);t=time.perf_counter();prob,loss=evaluate(split);sync(device)
            result['evaluation'][split]={'inference_seconds':time.perf_counter()-t,'loss':None if split.startswith('oos') else loss,'metrics':export_predictions(out,split,frame(split),prob)}
    write_json(out/'metrics.json',result);return result
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--model-source');parser.add_argument('--device',choices=['cpu','mps','cuda']);args=parser.parse_args()
    try:run(args)
    except Exception:
        tag='distilbert_smoke' if args.smoke else 'distilbert';out=ROOT/'source_code/stage2_results'/tag;out.mkdir(parents=True,exist_ok=True);(out/'failure.log').write_text(traceback.format_exc());raise
