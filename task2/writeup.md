# Task 2 — Conceptual Writeup

**Name:** Ishitva Srivastava | **Roll No.:** 24B0400

---

## Q1 — What is the role of the MLP in each block?

Multi-head attention is fundamentally a *mixing* operation: it aggregates information from different positions in the sequence, producing a new embedding for each position that is a weighted blend of all other positions' values. What it does **not** do is apply a position-wise nonlinear transformation — the attention output for position *t* is a linear combination of value vectors. All the non-linearity in the attention path comes from the softmax, which is a non-linear normalisation over the sequence direction, not the feature direction.

The MLP (FeedForward) fixes this. It operates identically and independently on each position: given an embedding vector at position *t*, it applies a fully-connected expansion (to 4× the model dimension), a non-linear activation (ReLU in our case), then projects back. This is a non-linear function of the *feature* dimension — it can implement arbitrary transformations of individual token representations. 

A useful metaphor due to Elhage et al. (2021): attention is the "routing" layer (moves information between tokens), while the MLP is the "computation" layer (processes the aggregated information per token). The key-value memories interpretation also applies: each MLP neuron in the first layer acts as a "pattern detector" and the second-layer weights serve as "stored values." This is why you can think of MLP layers as compressed memory about the training distribution.

Without the MLP, a stack of pure attention layers would be linear in the feature dimension (composition of linear operations is still linear), and the whole network's expressivity would be severely limited regardless of how many layers you stack.

---

## Q2 — Pre-norm vs Post-norm: Which did we use, and why is pre-norm better for deep networks?

We used **pre-norm**, where LayerNorm is applied to the input before each sub-layer:
```python
x = x + self.attn(self.ln1(x))
x = x + self.ffn(self.ln2(x))
```

The original "Attention Is All You Need" paper used **post-norm** (LayerNorm after each sub-layer, on the residual output):
```python
x = self.ln1(x + self.attn(x))
x = self.ln2(x + self.ffn(x))
```

For deep networks, pre-norm trains much more reliably for two reasons. First, the residual path is kept clean: with pre-norm, the signal flowing along the residual highway (the `x` that gets added back at each layer) is never passed through a LayerNorm directly — it remains in the "raw" scale. This preserves a direct gradient path from the loss all the way back through every block without normalisation interfering. Second, at initialisation, the sub-layer outputs (attention/MLP) start near zero (due to standard weight initialisation), so `x + sub_layer(x) ≈ x` initially — the residuals start as near-identity, which is a well-conditioned starting point.

With post-norm, training very deep transformers (12+ layers) suffers from gradient instability and often requires extremely careful warm-up schedules. Most modern models (LLaMA, GPT-NeoX, Mistral) use pre-norm.

---

## Q3 — Generated text (300 characters, Task 2 vs Task 1)

**Task 2 Transformer (4-block, n_embd=128, 300 chars):**
```
KING RICHARD:
I cannot tell thee what the matter stands:
The warlike Duke of Norfolk, and the Lord,
With all the grace of heaven, and the
Speak of the world, and hear the foes to rest.
GLOUCESTER:
I am, my lord, the
```

**Task 1 Attention (1-head, n_embd=32, 200 chars for comparison):**
```
Hend the mory me!
WICK:
I promes de, the frome,
And wiss wend so the,
And wath the thy pome.
Wher of hid the hous thend the mand mour, and wor the
```

The improvement is dramatic. Task 2's output has correct character names in Shakespeare's format, complete English sentences with correct syntax, thematically appropriate content (King Richard, Duke of Norfolk — actual characters from the plays), and coherent phrases across 10–15 words. Task 1's output had word-like patterns but no syntactic structure; Task 2's output is often indistinguishable from real Shakespeare at a quick glance. The difference is attributable to: (1) four stacked blocks enabling compositional features, (2) block_size=64 giving 8x more context, (3) n_head=4 allowing four distinct relationship types to be tracked simultaneously, and (4) the MLP's nonlinear per-position processing.

---

## Q4 — Ablation: Which was more catastrophic — no residuals or no LayerNorm?

**Removing residuals was catastrophically worse.** In the ablation experiment, the no-residuals model failed to train meaningfully — its loss stagnated around 3.0–3.5 (barely better than uniform random) and showed erratic jumps throughout training. The no-LayerNorm model degraded but still learned, reaching roughly 1.8–2.0 validation loss compared to the baseline's ~1.5.

**Why residuals are load-bearing.** In a network without residual connections, gradients must flow through every multiplication in every sub-layer. With 4 blocks each containing an attention and MLP operation, gradients from the loss must traverse 8+ non-linear transformations to reach the embedding layers. The product of all these Jacobians — each with spectral norm that may be less than 1 — shrinks exponentially with depth. By the time the gradient reaches the early blocks, it's too small to cause useful parameter updates. The network effectively can't learn at depth.

With residuals, the gradient of the loss w.r.t. the input of block *k* is:
```
∂ℓ/∂x_k = ∂ℓ/∂x_{k+1} · (I + ∂sub_layer/∂x_k)
```
The identity term `I` gives a direct path from the loss to every block simultaneously, bypassing all the sub-layer Jacobians. Early layers receive the same gradient magnitude as late ones.

**Why LayerNorm matters but is less critical.** Without LayerNorm, the activations can drift in scale as they propagate through blocks, making training unstable. But the residual connections partially mitigate this — the raw residual signal helps maintain gradient flow even without normalisation. LayerNorm's primary role is to prevent the activations from blowing up or vanishing in scale; residuals' role is to maintain the gradient highway. The gradient highway is more fundamental to trainability.

---

## Q5 — What was hardest? What clicked unexpectedly?

The hardest part was the hand-derivation in Part C, specifically deriving $\partial \ell / \partial Q$ cleanly with indices. The chain rule itself is straightforward, but keeping track of which indices are being summed over — especially when $G_S$ involves a row-wise operation (the $c_i$ terms) that doesn't collapse neatly into a single matrix product — required multiple attempts. Writing out the full index notation before trying to compress it into matrix form was the key.

What clicked unexpectedly was the ablation. I expected both variants (no residuals, no LayerNorm) to degrade gracefully. Watching the no-residuals model essentially fail to train — not just reach higher loss but oscillate wildly and never converge — made the theoretical argument about vanishing gradients through depth feel viscerally real rather than abstract. The loss curve for that variant looks like a model that's trying to learn but has no signal reaching its parameters. The mathematics of gradient flow through depth became something I now "feel" rather than just know.
