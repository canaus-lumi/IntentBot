"""Run from project root: python -m uvicorn application.main:app."""
from contextlib import asynccontextmanager
import logging
import json
from queue import Queue
from threading import Thread
from typing import Literal
from uuid import UUID
from fastapi import FastAPI, HTTPException, Request as HTTPRequest, Depends
from copy import copy
from application.connections import PROVIDERS, endpoint, headers
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from application.inference import ModelStore
from application.llm_client import LLMClient
from application.routing import respond

@asynccontextmanager
async def lifespan(app):
    try:
        app.state.store = ModelStore()
        app.state.load_error = None
    except Exception:
        logging.exception('Model configuration failed')
        app.state.store = None
        app.state.load_error = 'Model configuration unavailable. Check server logs and model setup.'
    app.state.llm = LLMClient()
    yield

app = FastAPI(title='IntentBot API', version='1.0.0', lifespan=lifespan)
class Turn(BaseModel):
    role: Literal["user","assistant"]
    content: str = Field(max_length=2000)


class Request(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: str = Field(strict=True, min_length=1, max_length=2000)
    model: Literal['distilbert','baseline','adaptive','pure_llm'] = 'distilbert'
    free_chat: bool = False
    session_id: UUID | None = None
    history: list[Turn] = Field(default_factory=list, max_length=8)
    @field_validator('text')
    @classmethod
    def valid_text(cls, value):
        if not value.strip(): raise ValueError('Text must not be empty or whitespace-only.')
        if any(ord(c)<32 and c not in '\n\t\r' for c in value): raise ValueError('Unsupported control characters.')
        return value

@app.get('/health')
def health():
    store=app.state.store
    ready=list(store.models) if store else []
    status='ok' if len(ready)==2 else 'degraded' if ready else 'unavailable'
    return JSONResponse(status_code=200 if ready else 503, content=dict(status=status,default_model='distilbert',llm_status=app.state.llm.last_status,llm_configured=bool(app.state.llm.key),loaded_models=ready,errors=store.errors if store else {'configuration':app.state.load_error}))

@app.get('/models')
def models():
    store=app.state.store
    if store is None: raise HTTPException(503, app.state.load_error)
    return {'default_model':'distilbert','models':[dict(name=n,available=n in store.models,threshold=c['threshold'],device='cpu',error=store.errors.get(n)) for n,c in store.config.items()]}

def request_client(request: HTTPRequest):
    h = request.headers
    provider_id = h.get("X-IntentBot-Provider")
    if provider_id is None:
        return app.state.llm
    provider = next((p for p in PROVIDERS if p.replace(" · ", "-") == provider_id), None)
    workspace = h.get("X-IntentBot-Workspace", "")
    model = h.get("X-IntentBot-Model", "")
    auth = h.get("Authorization", "")
    if not provider or not auth.startswith("Bearer "):
        raise HTTPException(400, "Invalid provider configuration.")
    try:
        headers(provider, workspace, model, auth[7:])
        url = endpoint(provider, workspace)
    except ValueError:
        raise HTTPException(400, "Invalid provider configuration.") from None
    client = copy(app.state.llm)
    client.key, client.url, client.model = auth[7:], url, model
    return client


@app.post("/llm/check")
def check(llm=Depends(request_client)):
    def validate(content):
        if not isinstance(content, str) or not content.strip():
            raise ValueError("No text returned")
        return True
    _, _, error = llm.complete([{"role": "user", "content": "Reply only with OK."}], validate, 24)
    return {"error": error}


def run(body: Request, classify_only: bool, llm, on_chunk=None):
    if app.state.store is None and body.model != "pure_llm":
        raise HTTPException(503, app.state.load_error)
    try:
        return respond(app.state.store, llm, body.text, body.model, classify_only,
                       history=[turn.model_dump() for turn in body.history],
                       on_chunk=on_chunk, dispatch_services=True, free_chat=body.free_chat,
                       session_id=str(body.session_id) if body.session_id else None)
    except LookupError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logging.exception("Inference failed")
        raise HTTPException(500, "Inference failed. Please retry or select another model.") from exc


@app.post("/predict")
def predict(body: Request, llm=Depends(request_client)):
    return run(body, True, llm)


@app.post("/chat")
def chat(body: Request, llm=Depends(request_client)):
    return run(body, False, llm)


@app.post("/chat/stream")
def stream_chat(body: Request, llm=Depends(request_client)):
    def events():
        queue = Queue()

        def work():
            try:
                result = run(body, False, llm, lambda text: queue.put({"delta": text}))
                queue.put({"result":result})
            except HTTPException as exc:
                queue.put({"error":exc.detail})
            finally:
                queue.put(None)

        Thread(target=work, daemon=True).start()
        while True:
            item = queue.get()
            if item is None:
                break
            yield json.dumps(item) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")
