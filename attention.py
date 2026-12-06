import numpy as np

def softmax(x):
    #learn how softmax works mathematically
    #raise e to the power of the values, add to total, then divide to create probabilities that add to 1
    x = x - x.max(axis = -1, keepdims = True) #incase x values are very large, prevents overflow, axis = -1 means work across columns (last dimension, same as 1 in 2D)
    e = np.exp(x)
    return e / e.sum(axis = -1, keepdims = True)

def attention_loop(Q, K, V): #Q: queries (array of query vectors), K: keys, V: values
    n, d = Q.shape #stores the input dimensions
    out = np.zeros_like(V) #creates properly dimensioned output vector with all 0s
    for i in range(n): #per every token
        scores = np.array([Q[i] @ K[j] for j in range(n)] / np.sqrt(d)) #dot product each token by every token including itself, then divide by sqrtd to prevent values from getting too large
        weights = softmax(scores)
        out[i] = sum(weights[j] * V[j] for j in range(n)) #weighted average of value vectors, higher weights means more value gets copied in
    return out

def attention(Q, K, V): #vectorized attention, entire matrix at once, not row by row
    d = Q.shape[-1]
    scores = np.einsum('id,jd->ij', Q, K) / np.sqrt(d) #einsum names each array dimension w/ letter, then says which letters to multiply + sum
    #shape (n, n)
    #Q has id, K has jd, so takes the dot products of i and j
    weights = softmax(scores) #same
    return np.einsum('ij, jd->id', weights, V) #shape (n, d)

def windowed_attention(Q, K, V, w): #limits tokens to a neighborhood of w positions on either side, rather than having each token look at all others
    n, d = Q.shape
    scores = np.einsum('id,jd->ij', Q, K)/ np.sqrt(d)
    i = np.arange(n)[:, None] #make column
    j = np.arange(n)[None, :] #make row
    scores = np.where(np.abs(i-j) <= w, scores, -np.inf) #keeps where distance is <= w, and replaces with -inf otherwise since exp(-inf) ~ 0
    weights = softmax(scores)
    return np.einsum('ij,jd->id', weights, V) #weighted average based on softmax weights

def windowed_attention_fast(Q, K, V, w): #windowed but without going thru the entire matrix first
    n, d, = Q.shape
    out = np.zeros_like(V)
    for i in range(n):
        lo = max(0, i - w) #restrict range
        hi = min(n, i + w + 1)
        scores = K[lo:hi] @ Q[i] / np.sqrt(d)
        weights = softmax(scores)
        out[i] = weights @ V[lo:hi]
    return out



if __name__ == "__main__":
    print(softmax(np.array([1.0, 2.0, 3.0])))
    print(softmax(np.array([2.0, 4.0, 6.0])))
    print("\nTesting naive loop attention:")
    rng = np.random.default_rng(0)
    Q = rng.standard_normal((4,3))
    K = rng.standard_normal((4,3))
    V = rng.standard_normal((4,3))
    out = attention_loop(Q, K, V)
    out2 = attention(Q, K, V)
    print("Output shape:", out.shape)
    print("Output:\n", out)
    print("Match:", np.allclose(out, out2)) #compares equality with a tolerance