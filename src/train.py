"""Train the custom GPT-style language model."""
from __future__ import annotations
import argparse, csv, json, math, os, random, time
import numpy as np
import torch
import yaml
from src.checkpoint import build_resume_signature, load_checkpoint, save_checkpoint
from src.data import download_tiny_shakespeare, encode_texts_to_array, get_batch, load_tinystories_texts
from src.model import TransformerConfig, TransformerLM
from src.tokenizer import encode, load_tokenizer, train_bpe_tokenizer, vocab_size_of

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def get_lr(step,cfg):
    tr=cfg["training"]; warm=tr["warmup_steps"]
    if warm and step<warm: return tr["learning_rate"]*(step+1)/warm
    span=max(1,tr["max_steps"]-warm); progress=min(1.0,max(0.0,(step-warm)/span))
    return tr["min_lr"]+0.5*(tr["learning_rate"]-tr["min_lr"])*(1+math.cos(math.pi*progress))

@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, device, iters):
    model.eval(); result={}
    for name,data in (("train",train_data),("val",val_data)):
        losses=[]
        for _ in range(iters):
            x,y=get_batch(data,cfg["training"]["batch_size"],cfg["model"]["block_size"],device)
            _,loss,_=model(x,y); losses.append(loss.item())
        result[name]=sum(losses)/len(losses)
    model.train(); return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True); p.add_argument("--max_steps",type=int)
    p.add_argument("--resume"); a=p.parse_args()
    with open(a.config,encoding="utf-8") as f: cfg=yaml.safe_load(f)
    if a.max_steps is not None: cfg["training"]["max_steps"]=a.max_steps
    if cfg["training"]["max_steps"]<1: p.error("max_steps must be positive")
    seed_everything(cfg.get("seed",42))
    device="cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(cfg["paths"]["checkpoint_dir"],exist_ok=True)
    os.makedirs(cfg["paths"]["log_dir"],exist_ok=True)
    tok_path=cfg["paths"]["tokenizer"]
    if os.path.isfile(tok_path): tok=load_tokenizer(tok_path)
    else:
        if cfg["data"]["dataset"]=="tinystories":
            texts=load_tinystories_texts("train",cfg["data"].get("max_train_stories"),cfg.get("seed",42))
        elif cfg["data"]["dataset"]=="tinyshakespeare":
            texts=[download_tiny_shakespeare(cfg["data"]["tinyshakespeare_path"])]
        else: raise ValueError("unsupported dataset: "+str(cfg["data"]["dataset"]))
        tok=train_bpe_tokenizer(texts,cfg["model"]["vocab_size"],tok_path)
    actual_vocab=len(tok.get_vocab())
    if actual_vocab!=cfg["model"]["vocab_size"]:
        raise ValueError("tokenizer vocab {} != configured vocab {}".format(actual_vocab,cfg["model"]["vocab_size"]))
    enc=lambda s: encode(tok,s)
    if cfg["data"]["dataset"]=="tinystories":
        train_texts=load_tinystories_texts("train",cfg["data"].get("max_train_stories"),cfg.get("seed",42))
        val_texts=load_tinystories_texts("validation",cfg["data"].get("max_val_stories",2000),cfg.get("seed",42))
    else:
        full=download_tiny_shakespeare(cfg["data"]["tinyshakespeare_path"]); cut=int(.9*len(full))
        train_texts,val_texts=[full[:cut]],[full[cut:]]
    train_data=encode_texts_to_array(enc,train_texts); val_data=encode_texts_to_array(enc,val_texts)
    resume_signature=build_resume_signature(cfg,tok_path,train_data,val_data)
    mc=TransformerConfig(**cfg["model"]); model=TransformerLM(mc).to(device)
    decay,no_decay=[],[]
    for _,param in model.named_parameters():
        (decay if param.dim()>=2 else no_decay).append(param)
    opt=torch.optim.AdamW([{"params":decay,"weight_decay":cfg["training"]["weight_decay"]},
                           {"params":no_decay,"weight_decay":0.0}],
                          lr=cfg["training"]["learning_rate"],
                          betas=tuple(cfg["training"].get("betas",[.9,.95])))
    use_amp=device=="cuda"
    amp_dtype=torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    # Construct the scaler before loading a checkpoint so its state can be restored.
    scaler=torch.amp.GradScaler("cuda",enabled=use_amp and amp_dtype==torch.float16)
    runtime_signature = {
        "device": device,
        "amp_dtype": str(amp_dtype),
        "torch_version": str(torch.__version__),
    }
    if use_amp:
        properties = torch.cuda.get_device_properties(0)
        runtime_signature["gpu_name"] = properties.name
        runtime_signature["compute_capability"] = [
            properties.major, properties.minor
        ]
    start=0
    if a.resume:
        ckpt=load_checkpoint(a.resume,model,opt,map_location=device,restore_rng=False,scaler=scaler)
        if ckpt.get("config",{}).get("model")!=cfg.get("model"):
            raise ValueError("checkpoint architecture/config does not match requested config")
        extra = ckpt.get("extra", {})
        if extra.get("resume_signature") != resume_signature:
            raise ValueError(
                "checkpoint data/tokenizer/training fingerprint mismatch; "
                "resume with the same seed, dataset, tokenizer, model, and "
                "training settings (max_steps may be extended)"
            )
        saved_runtime = extra.get("runtime_signature")
        if saved_runtime is not None:
            runtime_matches = saved_runtime == runtime_signature
        else:
            # Backward compatibility with checkpoints created before runtime
            # metadata was added, while still checking device and precision.
            runtime_matches = (
                extra.get("device") == device
                and extra.get("amp_dtype") == str(amp_dtype)
            )
        if not runtime_matches:
            raise ValueError(
                "checkpoint runtime mismatch; resume with the same device, "
                "GPU model, precision mode, and PyTorch version"
            )
        start=int(ckpt["step"])
        from src.checkpoint import restore_rng_state
        restore_rng_state(ckpt.get("rng_state"))
    if start>=cfg["training"]["max_steps"]: raise ValueError("checkpoint already reached max_steps")
    log_path=os.path.join(cfg["paths"]["log_dir"],cfg["paths"].get("log_name","train.csv"))
    rows=[]
    if a.resume and os.path.isfile(log_path.replace(".csv",".json")):
        with open(log_path.replace(".csv",".json"),encoding="utf-8") as f: rows=json.load(f)
    t0=time.time(); model.train()
    for step in range(start,cfg["training"]["max_steps"]):
        lr=get_lr(step,cfg)
        for group in opt.param_groups: group["lr"]=lr
        x,y=get_batch(train_data,cfg["training"]["batch_size"],mc.block_size,device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=amp_dtype,enabled=use_amp):
            _,loss,_=model(x,y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["training"]["grad_clip"])
        scaler.step(opt); scaler.update()
        if step%cfg["training"]["eval_interval"]==0 or step==cfg["training"]["max_steps"]-1:
            losses=estimate_loss(model,train_data,val_data,cfg,device,cfg["training"]["eval_iters"])
            row={"step":step+1,"train_loss":losses["train"],"val_loss":losses["val"],
                 "val_perplexity":math.exp(min(losses["val"],80)),"lr":lr,"elapsed_s":time.time()-t0}
            rows.append(row)
            with open(log_path,"w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerows(rows)
            with open(log_path.replace(".csv",".json"),"w",encoding="utf-8") as f: json.dump(rows,f,indent=2)
            print(json.dumps(row))
        if (step+1)%cfg["training"]["checkpoint_interval"]==0 or step==cfg["training"]["max_steps"]-1:
            path=os.path.join(cfg["paths"]["checkpoint_dir"],"ckpt_step_{}.pt".format(step+1))
            save_checkpoint(
                path, model, opt, step + 1, cfg,
                {"amp_dtype": str(amp_dtype), "device": device,
                 "resume_signature": resume_signature,
                 "runtime_signature": runtime_signature},
                scaler=scaler,
            )
            print("saved",path)
    print("Training complete: {} steps on {}".format(cfg["training"]["max_steps"]-start,device))

if __name__=="__main__": main()
