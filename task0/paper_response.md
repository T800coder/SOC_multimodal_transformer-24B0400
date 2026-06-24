# Task 0 — Paper Response: "Attention Is All You Need" (Vaswani et al., 2017)

**Name:** Ishitva Srivastava | **Roll No.:** 24B0400 | **Repo:** SOC_multimodal_transformer-24B0400

---

## Q1 — What problem were the authors solving, and what were they replacing?

Before 2017, the dominant paradigm for sequence-to-sequence tasks like machine translation was recurrent neural networks (RNNs) — particularly LSTMs and GRUs — often combined with an attention mechanism bolted on top. The core bottleneck of RNNs is that they process tokens strictly left-to-right: the hidden state at step *t* depends on step *t−1*, which depends on *t−2*, and so on. This sequential dependency makes parallelisation across the time dimension impossible during training, which means long sequences are both slow and difficult for the model — gradients have to travel through many multiplicative steps to reach early tokens, often vanishing or exploding along the way. The "Attention Is All You Need" paper proposed replacing this recurrent backbone entirely with a new architecture — the **Transformer** — whose sole relational mechanism is attention. There are no recurrences and no convolutions; every token can directly attend to every other token in a single parallel operation. The authors showed this achieves better translation quality in a fraction of the training time, reaching then-state-of-the-art BLEU scores on English-to-German and English-to-French benchmarks.

---

## Q2 — What is self-attention computing? (Explained from scratch)

Imagine you are reading the sentence "The bank can guarantee deposits will be safe." The word "bank" is ambiguous — it could mean a financial institution or a river bank. To resolve it, you look at the other words: "deposits", "guarantee", "safe" — and those words vote, in proportion to their relevance, to help you understand "bank." That voting process is essentially self-attention.

More precisely: you have a sequence of *T* vectors (one per token), each of dimension *d*. Self-attention linearly projects each vector into three different vectors — a **query** (Q), a **key** (K), and a **value** (V). You can think of the query as "what am I looking for?", the key as "what do I offer to searchers?", and the value as "what information do I actually carry?"

For each position *t*, you compute a dot product between its query and the keys of *all other positions*. This gives a raw score measuring "how compatible is position *t*'s question with position *s*'s offering?" You divide by √*d* to prevent the scores from growing too large (more on that in the writeups), apply a softmax to turn scores into a probability distribution summing to 1, and then take a weighted sum of the value vectors using those probabilities. The result is a new vector for position *t* that has "gathered" relevant information from all positions in proportion to their relevance.

Crucially, this happens for *all* positions simultaneously, in one matrix multiplication — that's where the parallelism comes from. The operation is: **Attention(Q, K, V) = softmax(QKᵀ / √d) · V**.

Self-attention therefore replaces sequential, position-by-position communication with a single global, content-based information routing step. Every token's updated representation is a weighted blend of all other tokens' values, where the blending weights are learned dynamically based on content rather than fixed by position.

---

## Q3 — Three specific things I didn't fully understand

1. **Multi-head concatenation and the projection back.** I understand that running *h* parallel attention heads lets different heads specialise on different relationships. But I don't fully understand why the concatenated output needs to be projected back by a matrix *W^O*, rather than just summing the heads. Concretely: if each head already produces a vector of dimension *d_model/h*, why isn't the concatenated vector of dimension *d_model* already in the right space without further transformation? What information does *W^O* add that the heads themselves couldn't provide?

2. **Positional encodings with sinusoids.** The paper uses sine and cosine functions at different frequencies as position embeddings, and claims the model can extrapolate to unseen sequence lengths. The formulas make sense term by term, but I don't see intuitively why a fixed sinusoidal function of position gives the model enough signal to distinguish *every* pair of positions without conflicts, especially for long sequences. I'd like to understand the dot-product relationship between two positional encodings at positions *i* and *j* — the paper claims it depends only on the relative offset *i−j*, which is a nice property, but I couldn't reproduce the derivation.

3. **Label smoothing in training.** Section 5.4 mentions using label smoothing of ε = 0.1, which "hurts perplexity but improves accuracy and BLEU." I know label smoothing means not assigning probability 1.0 to the true label during training, but I don't understand the mechanism by which it hurts perplexity while improving BLEU. If the model is less confident at every step, it seems like both metrics would degrade — what is the tradeoff actually capturing?
