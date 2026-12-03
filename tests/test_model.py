import pytest
import torch
from src.model import TransformerConfig, TransformerLM, sinusoidal_positional_embedding

def tiny():
    return TransformerLM(TransformerConfig(vocab_size=32,block_size=16,n_layer=2,
        n_head=2,n_embd=16,dropout=0.0))

def test_forward_shape_and_loss():
    m=tiny(); x=torch.randint(0,32,(2,8)); logits,loss,_=m(x,x)
    assert logits.shape==(2,8,32) and torch.isfinite(loss)

def test_causal_future_token_isolation():
    torch.manual_seed(1); m=tiny().eval()
    x=torch.randint(0,32,(1,8)); changed=x.clone(); changed[0,7]=(changed[0,7]+1)%32
    a=m(x)[0]; b=m(changed)[0]
    torch.testing.assert_close(a[:,:7],b[:,:7],rtol=0,atol=0)

def test_kv_cache_matches_full_prefix_logits():
    torch.manual_seed(2); m=tiny().eval()
    x=torch.randint(0,32,(1,8)); full=m(x)[0]
    cache=None; pieces=[]
    for i in range(x.size(1)):
        logits,_,cache=m(x[:,i:i+1],past_key_values=cache,use_cache=True)
        pieces.append(logits)
    torch.testing.assert_close(torch.cat(pieces,dim=1),full,rtol=1e-5,atol=1e-6)

def test_cached_and_uncached_greedy_generation_match():
    torch.manual_seed(3); m=tiny().eval()
    x=torch.randint(0,32,(1,5))
    a=m.generate(x,8,temperature=0,use_cache=True)
    b=m.generate(x,8,temperature=0,use_cache=False)
    assert torch.equal(a,b)

def test_context_limit_and_invalid_config():
    m=tiny()
    with pytest.raises(ValueError): m(torch.zeros((1,17),dtype=torch.long))
    with pytest.raises(ValueError): TransformerConfig(n_embd=15,n_head=2).validate()

def test_sinusoidal_embedding_odd_dimension():
    pe=sinusoidal_positional_embedding(5,7)
    assert pe.shape==(5,7) and torch.isfinite(pe).all()

def test_generation_argument_validation():
    with pytest.raises(ValueError): tiny().generate(torch.ones((1,2),dtype=torch.long),2,temperature=-1)
    with pytest.raises(ValueError): tiny().generate(torch.ones((1,2),dtype=torch.long),2,top_p=0)


def test_cached_and_uncached_generation_match_across_context_rollover():
    torch.manual_seed(17)
    model = tiny().eval()
    prompt = torch.randint(0, 32, (1, 16))
    cached = model.generate(prompt, 5, temperature=0, use_cache=True)
    uncached = model.generate(prompt, 5, temperature=0, use_cache=False)
    assert torch.equal(cached, uncached)
    assert cached.shape == (1, 21)


@pytest.mark.parametrize("token_id", [-1, 32])
def test_cpu_forward_rejects_token_ids_outside_vocabulary(token_id):
    model = tiny()
    inputs = torch.tensor([[token_id]], dtype=torch.long)
    with pytest.raises(ValueError, match="token ID outside"):
        model(inputs)


def test_forward_rejects_empty_sequence_and_wrong_token_dtype():
    model = tiny()
    with pytest.raises(ValueError, match="non-empty"):
        model(torch.empty((1, 0), dtype=torch.long))
    with pytest.raises(TypeError, match="torch.long"):
        model(torch.ones((1, 3), dtype=torch.float32))
