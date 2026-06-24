# Task 1 — Conceptual Writeup

**Name:** Ishitva Srivastava | **Roll No.:** 24B0400

---

## Q1 — Why do we divide attention scores by √d_k?

When we compute the raw attention scores as Q Kᵀ, we're taking dot products between query and key vectors of dimension *d_k*. If each element of Q and K is drawn independently from a standard normal distribution (mean 0, variance 1), then the dot product Q · K = Σ q_i k_i is a sum of *d_k* independent products of standard normals. Each product q_i k_i has mean 0 and variance 1, so the sum has mean 0 and variance **d_k**. The standard deviation of the dot product therefore scales as √d_k.

This matters because the softmax function is extremely sensitive to scale. If the input scores have large magnitudes — say 40 or 50 rather than 1 or 2 — the softmax output becomes nearly one-hot: nearly all the probability mass concentrates on the single highest-scoring position, and every other position gets essentially zero weight. In that regime, the softmax gradient (∂p/∂s, which depends on p_i(δ_ij - p_j)) becomes tiny everywhere except the peak. Practically, gradients stop flowing to anything that isn't the maximum, and the model can't learn.

Dividing by √d_k normalises the scores back to unit variance (standard deviation ≈ 1) regardless of how large *d_k* is. The softmax then operates in a range where it's neither too flat (uniform attention, no discrimination) nor too peaked (near-one-hot, no gradient). This is the formal motivation: the scaling factor keeps softmax in its informative, gradient-permissive regime.

---

## Q2 — Why apply the causal mask before softmax (not after)?

The **correct** approach adds −∞ to future-position scores before softmax. Because exp(−∞) = 0, those positions contribute zero to the softmax denominator and receive zero probability — cleanly, regardless of the magnitude of the other scores. The resulting attention distribution is a proper probability distribution over the past and present (sums to 1), and gradients flow normally through the softmax to the positions that were allowed.

If you instead applied the mask **after** softmax by zeroing out future positions, you would first run softmax over all positions (including future ones that "shouldn't exist"), get a distribution that sums to 1 across all T positions, and then zero out entries. The remaining entries no longer sum to 1 — you've destroyed the probability simplex structure. Any downstream computation (like the weighted sum of values) would be using unnormalised weights, producing wrong outputs. Moreover, gradients would have already propagated incorrectly through the softmax before hitting the mask.

The before-softmax approach ensures the model literally never "sees" future positions — they are killed before the normalisation step, so the valid positions share the full probability mass. This is both mathematically correct and crucial for the autoregressive generation guarantee.

---

## Q3 — Q, K, V in linear-algebra terms and by analogy

**Analogy.** Think of a library. You arrive with a search query (Q) — say "books about sailing." Each book has a searchable index card (K) describing its content, and the actual content inside (V). You compare your query against every index card (dot products), decide how relevant each card is (softmax → weights), and read a blended summary of the books weighted by relevance (weighted sum of V). The query controls what you look for; the keys control what gets surfaced; the values carry the actual information retrieved.

**Linear-algebra view.** All three are learned linear projections:

- **K = x W_K** where W_K ∈ ℝ^{C × d_k}: projects each token's representation into a space that represents *"what this token is offering to be found for."* The key-space is the searchable index.
- **Q = x W_Q** where W_Q ∈ ℝ^{C × d_k}: projects each token's representation into a space that represents *"what this token is searching for."* Query-space and key-space are designed to be compatible (same dimension d_k) so dot products make sense.
- **V = x W_V** where W_V ∈ ℝ^{C × d_v}: projects each token's representation into a space representing *"what information this token contributes when selected."* The value need not live in the same space as K or Q.

The projections are the crucial insight: raw token embeddings don't inherently separate "what I'm searching for" from "what I'm offering." The Q, K, V projections allow the same token to have different representations for each role, all learned end-to-end.

---

## Q4 — Why does single-head attention only marginally beat bigram?

The single-head model has three limitations compounding each other:

1. **Context length (BLOCK_SIZE = 8).** The model can only look at the 7 preceding characters. English has structures (rhymes, phrases, grammatical agreement) that span tens of characters. Eight tokens of context is barely enough to see the beginning of a short word.

2. **Depth (no stacking).** A single attention head followed by a single linear layer has no mechanism to compose features. Attention mixes information across positions, but it takes multiple stacked layers for that mixing to actually build up hierarchical representations (syllables → words → phrases).

3. **Capacity.** With n_embd = head_size = 32 and a single head, there are very few parameters and effectively one "relationship" the model can discover. Multi-head attention in Task 2 allows four simultaneous, independent ways of attending — drastically increasing what patterns can be captured.

The bottleneck here is not any single factor but the combination: tiny context, no depth, one head. Each of these compounds the others. The bigram model is essentially the lower bound on what's achievable with zero context; our one-head model barely goes beyond it.

---

## Q5 — Generated text comparison

**Bigram (200 chars):**
```
s whe t e d t s hishes ar hend t e at he hain
the the the hend mome
I thatit
I the the the
Whe s mst,
Win d
T th he e anthe s he he and te t t lllthe t ld he d
```

**Attention model (200 chars):**
```
Hend the mory me!
WICK:
I promes de, the frome,
And wiss wend so the,
And wath the thy pome.
Wher of hid the hous thend the mand mour, and wor the and ther:
And the the the thend to the mand
```

The bigram output has plausible character-level statistics (vowels, spaces at roughly the right frequency) but zero word-level coherence — it's just high-frequency n-grams. The attention output shows clear improvements: words like "the", "and", "wher" appear complete, capitalisation after newlines is learned, and there are vague phrase-like structures ("And wiss wend so the"). It is still nonsense but it has the *rhythm* of iambic pentameter — the model has picked up that Shakespeare repeats certain words and rhythmic patterns across a context of 8 characters.
