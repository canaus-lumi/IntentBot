"""V2 classification and response orchestration."""
import json
from pathlib import Path
from time import perf_counter

from application.inference import REJECTION
from application.llm_client import structured
from application.prompts import messages
from application.service_dispatch import dispatch

ROOT = Path(__file__).resolve().parents[1]
LABELS = frozenset(json.loads((ROOT/"source_code/data/processed/label2id.json").read_text())) | {"oos"}
ROUTE_THRESHOLD = json.loads((ROOT/"source_code/adaptive_routing/routing_thresholds.json").read_text())["selected_threshold"]


def classify_local(store, text, mode):
    if mode == "adaptive":
        result = store.predict(text, "baseline")
        direct = result["confidence"] >= ROUTE_THRESHOLD
        if not direct:
            result = store.predict(text, "distilbert")
        path = ["baseline"] if direct else ["baseline", "distilbert"]
        if direct:
            result.update(threshold=ROUTE_THRESHOLD, accepted=True, status="Accepted")
    else:
        result = store.predict(text, mode)
        path = [mode]
    return dict(result, mode=mode, routing_path=path)


def respond(store, llm, text, mode, classify_only=False, *, history=(), on_chunk=None, dispatch_services=False, session_id=None, free_chat=False):
    start = perf_counter()
    stats = dict(api_calls=0, api_failures=0,input_tokens=0,output_tokens=0,total_tokens=0,
                 api_cost=0,llm_ms=None,llm_first_token_ms=None,usage_complete=True)
    error = None
    if mode == "pure_llm":
        free_chat = free_chat and not classify_only
        obj,stats,error = llm.complete(messages(text,LABELS,classify_only=classify_only, history=history, free_chat=free_chat),
                                       lambda raw: structured(raw,LABELS,with_reply=not classify_only),
                                       96 if classify_only else (2048 if free_chat else 256))
        intent = obj["intent"] if obj else None
        accepted = obj is not None and (free_chat or intent != "oos")
        reply = obj.get("reply", "") if accepted else REJECTION if obj else error
        result = dict(mode=mode,model=llm.model,predicted_intent=intent,accepted=accepted,
                      status="Accepted" if accepted else ("Error" if error else "Rejected"),
                      routing_path=["pure_llm"],free_chat=free_chat,classification_ms=stats["llm_ms"] if classify_only else None,
                      generation_ms=None,reply=reply,response_source="llm" if accepted else "oos" if obj else "error",
                      prediction_available=obj is not None)
    else:
        result = classify_local(store,text,mode)
        classification_ms = (perf_counter()-start)*1000
        accepted = result["accepted"]
        result.update(classification_ms=classification_ms,generation_ms=None,
                      response_source="template" if accepted else "oos",
                      prediction_available=True)
        intent = result["predicted_intent"]
        result["reply"] = store.responses[intent] if accepted else REJECTION
        service = dispatch(intent,text,session_id) if accepted and dispatch_services and not classify_only else {}
        result.update(service)
        if accepted and not classify_only and service.get("response_type","llm") == "llm":
            prompt = messages(text,LABELS,intent,history=history)
            reply,stats,error = llm.complete(prompt,lambda raw: raw.strip() or None,256,on_chunk=on_chunk)
            if reply:
                result.update(reply=reply,response_source="llm")
            elif not error:
                error = "LLM returned an empty reply."
            if result["response_source"] == "template":
                result["response_type"] = "template"
            result["generation_ms"] = stats["llm_ms"]
    if mode == "pure_llm" and not free_chat and accepted and dispatch_services and not classify_only:
        result.update(dispatch(intent,text,session_id))
    if result["status"] == "Rejected":
        result["response_type"] = "rejection"
    elif result["response_source"] == "llm":
        result["response_type"] = "llm"
    return dict(result,**stats,input_text=text,api_error=error,end_to_end_ms=(perf_counter()-start)*1000)
