import numpy as np
import pytest
from attention import softmax, attention_loop, attention, windowed_attention, windowed_attention_fast

def random_qkv(n, d, seed): #fixed seed, so every run uses same numbers
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n,d)), #Q
            rng.standard_normal((n,d)), #K
            rng.standard_normal((n,d))) #V

def test_output_shape():
    Q, K, V, = random_qkv(n=5, d=3, seed=1)
    assert attention(Q, K, V).shape == V.shape

def test_softmax_sum_one(): #check if softmax works properly
    x = np.random.default_rng(2).standard_normal((4,6))
    w = softmax(x)
    assert np.allclose(w.sum(axis=-1), 1.0) #axis=-1 collapses columns, leaving one per row
    assert (w >= 0).all()

def test_softmax_constant_shift(): #test if adding a constant to all values changes the softmax result
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(softmax(x), softmax(x + 5000))

@pytest.mark.filterwarnings("ignore::RuntimeWarning") #results are correct even if warnings are issued
def test_scaling_desaturation(): #test how dividing by sqrt(d) smooths out the attention peaks more
    d = 512
    rng = np.random.default_rng(3)
    Q = rng.standard_normal((1, d))
    K = rng.standard_normal((8, d))
    raw = Q @ K.T
    unscaled_max = softmax(raw).max()
    scaled_max = softmax(raw/np.sqrt(d)).max()
    assert unscaled_max > 0.9
    assert scaled_max < unscaled_max

def test_vectorized_matches(): #does loop and vectorized match
    Q, K, V = random_qkv(n=6, d=4, seed=4)
    assert np.allclose(attention(Q, K, V), attention_loop(Q, K, V))

def test_window_match_attention(): #if we expand window to encompass everything
    Q, K, V = random_qkv(n=6, d=4, seed=5)
    assert np.allclose(windowed_attention(Q, K, V, w = 6), attention(Q, K, V))

def test_zero_window(): #tests if still returns values if given 0, since tokens just see themselves
    Q, K, V = random_qkv(n=6, d=4, seed=6)
    assert np.allclose(windowed_attention(Q, K, V, w=0), V)

def test_fast_windowed_matches_masked():
    Q, K, V = random_qkv(n=10, d=4, seed=7)
    for w in [0, 1, 3]:
        assert np.allclose(windowed_attention_fast(Q, K, V, w),
                           windowed_attention(Q, K, V, w))