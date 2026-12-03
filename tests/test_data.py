import numpy as np
import pytest
from src.data import encode_texts_to_array, get_batch

def test_batch_shift_and_shape():
    data=np.arange(100,dtype=np.int64)
    x,y=get_batch(data,4,8,"cpu")
    assert x.shape==(4,8) and np.array_equal((y-x).numpy(),np.ones((4,8),dtype=np.int64))

def test_short_stream_rejected():
    with pytest.raises(ValueError): get_batch(np.arange(4),2,4,"cpu")

def test_empty_encoded_corpus_rejected():
    with pytest.raises(ValueError): encode_texts_to_array(lambda _: [],[""])
