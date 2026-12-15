"""Run from project root: python -m uvicorn application.main:app."""
from contextlib import asynccontextmanager
import logging
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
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
class Request(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: str = Field(strict=True, min_length=1, max_length=2000)
    model: Literal['distilbert','baseline','adaptive','pure_llm'] = 'adaptive'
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
    return JSONResponse(status_code=200 if ready else 503, content=dict(status=status,default_model='adaptive',loaded_models=ready,errors=store.errors if store else {'configuration':app.state.load_error}))

@app.get('/models')
def models():
    store=app.state.store
    if store is None: raise HTTPException(503, app.state.load_error)
    return {'default_model':'adaptive','models':[dict(name=n,available=n in store.models,threshold=c['threshold'],device='cpu',error=store.errors.get(n)) for n,c in store.config.items()]}

def run(body: Request, classify_only: bool):
    if app.state.store is None and body.model != "pure_llm":
        raise HTTPException(503, app.state.load_error)
    try:
        return respond(app.state.store, app.state.llm, body.text, body.model, classify_only)
    except LookupError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logging.exception("Inference failed")
        raise HTTPException(500, "Inference failed. Please retry or select another model.") from exc


@app.post("/predict")
def predict(body: Request):
    return run(body, True)


@app.post("/chat")
def chat(body: Request):
    return run(body, False)
