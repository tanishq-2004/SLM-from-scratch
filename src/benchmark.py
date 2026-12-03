"""Reproducible greedy generation benchmark: KV cache ON vs OFF."""
from __future__ import annotations
import argparse
import json
import statistics
import time
import torch
import yaml
from src.model import TransformerConfig, TransformerLM
from src.tokenizer import load_tokenizer

def sync(device):
    if device.type == "cuda": torch.cuda.synchronize(device)

@torch.inference_mode()
def measure(model, prompt, tokens, use_cache, warmup, repeats, device):
    for _ in range(warmup):
        model.generate(prompt, tokens, temperature=0, use_cache=use_cache)
    sync(device)
    samples=[]
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    for _ in range(repeats):
        sync(device); start=time.perf_counter()
        model.generate(prompt, tokens, temperature=0, use_cache=use_cache)
        sync(device); samples.append(time.perf_counter()-start)
    med=statistics.median(samples)
    peak=(torch.cuda.max_memory_allocated(device)/1024**2
          if device.type=="cuda" else None)
    return {"median_seconds":med,"tokens_per_second":tokens/med,
            "runs_seconds":samples,"peak_cuda_mb":peak}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--tokenizer",default=None); p.add_argument("--prompt",default="Once upon a time")
    p.add_argument("--new_tokens",type=int,default=100); p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--repeats",type=int,default=5); p.add_argument("--output",default="logs/kv_benchmark.json")
    a=p.parse_args()
    if a.new_tokens<1 or a.warmup<0 or a.repeats<1: p.error("invalid benchmark counts")
    with open(a.config,encoding="utf-8") as f: cfg=yaml.safe_load(f)
    tok=load_tokenizer(a.tokenizer or cfg["paths"]["tokenizer"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=TransformerLM(TransformerConfig(**cfg["model"])).to(device)
    ckpt=torch.load(a.checkpoint,map_location=device,weights_only=False)
    model.load_state_dict(ckpt["model"],strict=True); model.eval()
    bos=tok.token_to_id("<bos>")
    prompt_ids=[bos]+tok.encode(a.prompt).ids
    prompt=torch.tensor([prompt_ids[-cfg["model"]["block_size"]:]],device=device)
    torch.manual_seed(42)
    cached=measure(model,prompt,a.new_tokens,True,a.warmup,a.repeats,device)
    uncached=measure(model,prompt,a.new_tokens,False,a.warmup,a.repeats,device)
    result={"device":str(device),"prompt_tokens":prompt.size(1),"generated_tokens":a.new_tokens,
            "warmup_runs":a.warmup,"measured_runs":a.repeats,
            "kv_cache":cached,"no_cache":uncached,
            "speedup":uncached["median_seconds"]/cached["median_seconds"]}
    import os
    os.makedirs(os.path.dirname(os.path.abspath(a.output)),exist_ok=True)
    with open(a.output,"w",encoding="utf-8") as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
