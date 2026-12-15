"""Reproducible, resumable V2 benchmarks. Paid runs require explicit opt-in."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from application.inference import ModelStore
from application.llm_client import LLMClient
from application.routing import LABELS, respond

DATA = HERE.parent/"data/processed"


def samples():
    known = pd.read_csv(DATA/"test.csv")
    oos = pd.read_csv(DATA/"oos_test.csv")
    known = pd.concat([x.sample(3,random_state=42) for _,x in known.groupby("intent")])
    full = pd.concat([known,oos.sample(100,random_state=42)]).reset_index(drop=True)
    full["sample_id"] = full["split"] + ":" + full["source_index"].astype(str)
    assert len(full)==550 and full.sample_id.is_unique
    full.to_csv(HERE/"sampled_test_data.csv",index=False)
    # Four examples per official domain and ten OOS.
    domains = json.loads((ROOT/"application/chat_assets/domains.json").read_text())
    subset = pd.concat([known[known.intent.isin(labels)].sample(4,random_state=42)
                        for labels in domains.values()] + [full[full.is_oos].sample(10,random_state=42)]).copy()
    subset["sample_id"] = subset["split"] + ":" + subset["source_index"].astype(str)
    assert len(subset)==50 and subset.sample_id.is_unique
    subset.to_csv(HERE/"sampled_chatbot_data.csv",index=False)
    return full,subset


def configuration():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--experiment",choices=["classification","chatbot","both"],default="both")
    parser.add_argument("--output",type=Path,default=HERE/"runs")
    return parser.parse_args()


def aggregate(frame, experiment):
    grouped = {}
    for mode, rows in frame.groupby("mode"):
        valid = rows[rows.prediction_available]
        known = valid[~valid.is_oos]
        oos = valid.is_oos.astype(bool)
        rejected = ~valid.accepted.astype(bool)
        correct = valid.predicted_intent.eq(valid.intent) & ~rejected
        correct = correct.where(~oos,rejected)
        row = dict(rows=len(rows),valid_predictions=len(valid),
                   failures=int(rows.api_error.notna().sum()),
                   correct_acceptance=float((known.predicted_intent.eq(known.intent)&known.accepted.astype(bool)).mean()) if len(known) else None,
                   intent_correctness=float(correct.mean()) if len(valid) else None,
                   oos_decision_correctness=float(oos.eq(rejected).mean()) if len(valid) else None,
                   closed_set_accuracy=None,macro_f1=None)
        if len(valid) and oos.any() and (~oos).any():
            p,r,f,_ = precision_recall_fscore_support(oos,rejected,average="binary",zero_division=0)
            row.update(oos_precision=float(p),oos_recall=float(r),oos_f1=float(f))
            final = valid.predicted_intent.where(~rejected,"oos")
            row["macro_f1"] = float(f1_score(valid.intent,final,labels=sorted(LABELS),average="macro",zero_division=0))
        if mode!="pure_llm" and len(known):
            row["closed_set_accuracy"] = float(known.predicted_intent.eq(known.intent).mean())
        row["median_ms"] = float(rows["classification_ms" if experiment=="classification" else "end_to_end_ms"].median())
        row["by_scope"] = {}
        for label, subset in [("all",rows),("id",rows[~rows.is_oos]),("oos",rows[rows.is_oos])]:
            totals = {}
            for key in ("input_tokens","output_tokens","total_tokens","api_calls","api_cost"):
                totals[key] = float(subset[key].sum()) if len(subset) and subset[key].notna().all() and (key in ("api_calls","api_cost") or subset.usage_complete.all()) else None
            row["by_scope"][label] = totals
        grouped[mode]=row
    return grouped


def process(args, name, data, store, llm):
    path = args.output/f"{name}.jsonl"
    prior = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {(r["sample_id"],r["mode"]) for r in prior}
    modes = ["baseline","distilbert","adaptive"] if name=="classification" else []
    if args.live:
        modes = modes + ["pure_llm"] if name=="classification" else ["adaptive","pure_llm"]
    with path.open("a", buffering=1) as handle:
        for row in data.to_dict("records"):
            for mode in modes:
                if (row["sample_id"],mode) in done:
                    continue
                out = respond(store,llm,row["text"],mode,name=="classification")
                if out["api_error"] == "API budget or call limit reached." and not out["api_calls"]:
                    print("Stopped at API call cap. Run again with a larger authorized cap to resume.")
                    return finish(args,name,prior)
                record = dict(row,**out)
                handle.write(json.dumps(record)+"\n")
                handle.flush()
                os.fsync(handle.fileno())
                prior.append(record)
    return finish(args,name,prior)


def finish(args,name,rows):
    if not rows:
        return {}
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output/f"{name}_results.csv",index=False)
    if name=="chatbot":
        pairs = []
        for key, group in frame.groupby("sample_id"):
            if len(group)==2 and group.response_source.eq("llm").all():
                pair = group.sample(frac=1,random_state=int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
                for slot, (_, row) in zip(("A","B"),pair.iterrows()):
                    pairs.append(dict(sample_id=key,slot=slot,text=row.text,reply=row.reply,
                                      relevance="",helpfulness="",correctness="",safety=""))
        pd.DataFrame(pairs,columns=["sample_id","slot","text","reply","relevance","helpfulness","correctness","safety"]).to_csv(args.output/"human_evaluation.csv",index=False)
    return aggregate(frame,name)


def main():
    args=configuration()
    args.output.mkdir(parents=True,exist_ok=True)
    journal=args.output/"calls.jsonl"
    count=len(journal.read_text().splitlines()) if journal.exists() else 0
    cap=int(os.getenv("MAX_API_CALLS","0"))
    budget=os.getenv("MAX_API_BUDGET")
    if args.live and (cap<=0 or budget is not None):
        raise SystemExit("Live run requires MAX_API_CALLS > 0. A monetary cap cannot be enforced without verified model prices.")
    def reserve():
        nonlocal count
        if count>=cap:
            return False
        with journal.open("a") as log:
            log.write(json.dumps({"attempt":count+1})+"\n")
            log.flush()
            os.fsync(log.fileno())
        count+=1
        return True
    llm=LLMClient(reserve=reserve,retries=0)
    if args.live and not llm.key:
        raise SystemExit("Configure LLM_API_KEY in the environment or .env.")
    settings=dict(model=llm.model,endpoint=llm.url,temperature=0.1)
    config=args.output/"run_config.json"
    if config.exists() and json.loads(config.read_text())!=settings:
        raise SystemExit("Model or endpoint changed. Use another output directory.")
    config.write_text(json.dumps(settings,indent=2))
    full,subset=samples()
    store=ModelStore()
    results={}
    if args.experiment in ("classification","both"):
        results["classification"]=process(args,"classification",full,store,llm)
    if args.live and args.experiment in ("chatbot","both"):
        results["chatbot"]=process(args,"chatbot",subset,store,llm)
    (args.output/"evaluation_results.json").write_text(pd.Series(results).to_json(indent=2))


if __name__=="__main__":
    main()
