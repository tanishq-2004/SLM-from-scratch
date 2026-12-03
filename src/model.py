"""Decoder-only GPT-style Transformer implemented directly in PyTorch."""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class TransformerConfig:
    vocab_size: int = 8000
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    pos_type: str = "learned"
    bias: bool = False

    def validate(self):
        if self.vocab_size < 4 or self.block_size < 1:
            raise ValueError("vocab_size must be >=4 and block_size must be positive")
        if self.n_layer < 1 or self.n_head < 1 or self.n_embd < 1:
            raise ValueError("layer, head, and embedding dimensions must be positive")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.pos_type not in ("learned", "sinusoidal"):
            raise ValueError("pos_type must be 'learned' or 'sinusoidal'")

def sinusoidal_positional_embedding(block_size: int, n_embd: int) -> torch.Tensor:
    position = torch.arange(block_size, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, n_embd, 2, dtype=torch.float32) *
                    (-math.log(10000.0) / n_embd))
    pe = torch.zeros(block_size, n_embd)
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div[:pe[:, 1::2].shape[1]])
    return pe

class CausalSelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.n_embd = config.n_embd
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer("causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
            .view(1, 1, config.block_size, config.block_size), persistent=False)

    def forward(self, x, past_kv=None, use_cache=False):
        batch, seq, channels = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (batch, seq, self.n_head, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        past_len = 0
        if past_kv is not None:
            pk, pv = past_kv
            past_len = pk.size(2)
            k = torch.cat((pk, k), dim=2)
            v = torch.cat((pv, v), dim=2)
        total = k.size(2)
        if total > self.causal_mask.size(-1):
            raise ValueError("cached sequence exceeds configured context window")
        mask = self.causal_mask[:, :, past_len:past_len + seq, :total]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        y = (weights @ v).transpose(1, 2).contiguous().view(batch, seq, channels)
        return self.resid_dropout(self.proj(y)), ((k, v) if use_cache else None)

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias),
            nn.Dropout(config.dropout))
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)
    def forward(self, x, past_kv=None, use_cache=False):
        a, present = self.attn(self.ln1(x), past_kv, use_cache)
        x = x + a
        return x + self.mlp(self.ln2(x)), present

class TransformerLM(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        if config.pos_type == "learned":
            self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
            self.register_buffer("sinusoidal_pe", None)
        else:
            self.position_embedding = None
            self.register_buffer("sinusoidal_pe",
                sinusoidal_positional_embedding(config.block_size, config.n_embd))
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(param, mean=0.0,
                                std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None, past_key_values=None, use_cache=False):
        if idx.ndim != 2 or idx.size(1) == 0:
            raise ValueError("idx must have shape (batch, non-empty sequence)")
        if idx.dtype != torch.long:
            raise TypeError("idx must contain torch.long token IDs")
        # Inspect values explicitly on CPU. Calling .item() on CUDA tensors
        # synchronizes the device, so let the embedding kernel validate GPU
        # indices instead of forcing two host/device syncs per training batch.
        if idx.device.type == "cpu":
            if idx.numel() and (idx.min().item() < 0 or idx.max().item() >= self.config.vocab_size):
                raise ValueError("token ID outside configured vocabulary")
        past_len = 0
        if past_key_values is not None and past_key_values[0] is not None:
            past_len = past_key_values[0][0].size(2)
        seq = idx.size(1)
        if past_len + seq > self.config.block_size:
            raise ValueError("past + current sequence exceeds block_size")
        positions = torch.arange(past_len, past_len + seq, device=idx.device)
        x = self.token_embedding(idx)
        pos = (self.position_embedding(positions) if self.position_embedding is not None
               else self.sinusoidal_pe[positions])
        x = self.drop(x + pos)
        presents = []
        for i, block in enumerate(self.blocks):
            past = past_key_values[i] if past_key_values is not None else None
            x, present = block(x, past, use_cache)
            presents.append(present)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError("targets must have same shape as idx")
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1))
        return logits, loss, (presents if use_cache else None)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                 top_p=None, use_cache=True):
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be >= 1")
        if top_p is not None and not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        self.eval()
        cache = None
        for _ in range(max_new_tokens):
            # Keep the complete generated sequence in idx. Only crop the
            # model input to its context window; otherwise long generation
            # would silently discard the beginning of the returned sequence.
            if idx.size(1) > self.config.block_size:
                cache = None
            if not use_cache or cache is None:
                inp = idx[:, -self.config.block_size:]
            else:
                inp = idx[:, -1:]
            logits, _, new_cache = self(
                inp,
                past_key_values=cache if use_cache else None,
                use_cache=use_cache,
            )
            cache = new_cache
            logits = logits[:, -1, :]
            if temperature == 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < threshold, float("-inf"))
                if top_p is not None and top_p < 1.0:
                    vals, ids = torch.sort(logits, descending=True)
                    probs = F.softmax(vals, dim=-1)
                    remove = torch.cumsum(probs, dim=-1) - probs >= top_p
                    remove[:, 0] = False
                    vals = vals.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(1, ids, vals)
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, 1)
            idx = torch.cat((idx, nxt), dim=1)
        return idx
