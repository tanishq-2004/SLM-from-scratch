"""FastAPI inference service. Set MODEL_PATH and TOKENIZER_PATH before startup."""
from __future__ import annotations
import os
from contextlib import asynccontextmanager
import torch
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.model import TransformerConfig, TransformerLM
from src.tokenizer import decode, load_tokenizer

MODEL_PATH=os.getenv("MODEL_PATH","checkpoints/model_inference.pt")
TOKENIZER_PATH=os.getenv("TOKENIZER_PATH","checkpoints/tokenizer.json")
CONFIG_PATH=os.getenv("CONFIG_PATH","configs/small.yaml")
_model=None
_tokenizer=None
_block_size=None

class GenerateRequest(BaseModel):
    prompt: str = Field(default="Once upon a time",min_length=1,max_length=4000)
    max_new_tokens: int = Field(default=50,ge=1,le=512)
    temperature: float = Field(default=0.8,ge=0,le=2)
    top_k: int | None = Field(default=50,ge=1)
    top_p: float | None = Field(default=None,gt=0,le=1)

def load_model():
    global _model,_tokenizer,_block_size
    if _model is not None: return
    for path in (MODEL_PATH,TOKENIZER_PATH,CONFIG_PATH):
        if not os.path.isfile(path): raise FileNotFoundError("required model artifact not found: "+path)
    with open(CONFIG_PATH,encoding="utf-8") as f: cfg=yaml.safe_load(f)
    _tokenizer=load_tokenizer(TOKENIZER_PATH)
    if len(_tokenizer.get_vocab())!=cfg["model"]["vocab_size"]:
        raise ValueError("tokenizer vocabulary does not match model config")
    _block_size=cfg["model"]["block_size"]
    _model=TransformerLM(TransformerConfig(**cfg["model"]))
    ckpt=torch.load(MODEL_PATH,map_location="cpu",weights_only=True)
    if ckpt.get("format_version") != 1:
        raise ValueError("unsupported inference artifact; export it with python -m src.export")
    if ckpt.get("config",{}).get("model") != cfg["model"]:
        raise ValueError("inference artifact architecture does not match CONFIG_PATH")
    _model.load_state_dict(ckpt["model"],strict=True)
    _model.eval()

@asynccontextmanager
async def lifespan(_app):
    # Permit health checks before weights are mounted; generation returns 503.
    if all(os.path.isfile(p) for p in (MODEL_PATH,TOKENIZER_PATH,CONFIG_PATH)):
        load_model()
    yield


app=FastAPI(title="SLM from Scratch",version="0.1.0",lifespan=lifespan)

@app.get("/health")
def health():
    return {"status":"ok","model_loaded":_model is not None,"device":"cpu"}

@app.post("/generate")
def generate(req:GenerateRequest):
    try: load_model()
    except FileNotFoundError as exc: raise HTTPException(status_code=503,detail=str(exc))
    except Exception as exc: raise HTTPException(status_code=500,detail="model initialization failed: "+str(exc))
    bos=_tokenizer.token_to_id("<bos>")
    ids=[bos]+_tokenizer.encode(req.prompt).ids
    ids=ids[-_block_size:]
    idx=torch.tensor([ids],dtype=torch.long)
    try:
        with torch.inference_mode():
            out=_model.generate(idx,req.max_new_tokens,req.temperature,
                                req.top_k,req.top_p,use_cache=True)
        return {"prompt":req.prompt,"generated":decode(_tokenizer,out[0].tolist()),
                "prompt_tokens":len(ids),"total_tokens":int(out.size(1))}
    except (ValueError,RuntimeError) as exc:
        raise HTTPException(status_code=400,detail=str(exc))
