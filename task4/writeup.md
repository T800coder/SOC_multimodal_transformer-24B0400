# Task 4 — Conceptual Writeup

**Name:** Ishitva Srivastava | **Roll No.:** 24B0400

---

## Q1 — What is the exact difference between self-attention and cross-attention?

**Mechanically:** In self-attention, the query, key, and value projections all take the same input tensor `x`: `q, k, v = W_Q x, W_K x, W_V x`. In cross-attention, the query comes from one source (`x`, e.g. text) while the keys and values come from a separate source (`context`, e.g. image): `q = W_Q x, k = W_K context, v = W_V context`. That is literally the only code change.

**Semantically:** Self-attention lets each position in a sequence attend to other positions *within the same sequence* — text tokens aggregate information from other text tokens, or image patches from other image patches. Cross-attention lets positions in one sequence (text) attend to positions in an entirely different sequence (image), enabling information to flow between modalities. Self-attention is intra-modal; cross-attention is inter-modal.

---

## Q2 — Why is each sub-layer in the DecoderBlock causal or not?

The decoder block has three sub-layers:

**1. Causal self-attention (IS causally masked).**
Text generation is autoregressive: at generation step *t*, we produce the *t*-th token conditioned only on tokens 0 through *t−1*. If text tokens at position *t* could attend to position *s > t*, the model would be "seeing the future" during training, which means it would memorise the answer rather than learn to predict it. The causal mask enforces the correct left-to-right dependencies.

**2. Cross-attention onto image (is NOT causally masked).**
The image features are not generated token-by-token — the entire image is available at once. Every text token should be allowed to look at any image patch simultaneously, because there is no temporal ordering over image patches. Applying a causal mask here would mean early text tokens can only see early patches (top-left of image), which is arbitrary and harmful.

If the masks were swapped — causal cross-attention and non-causal self-attention — text generation would break entirely: the text tokens would be generating the future from context that includes itself (no self-attention mask = peek at future text), while needlessly restricting which image patches they can see.

**3. MLP (no mask of any kind).**
The MLP operates position-wise — it processes each token's feature vector independently, with no interaction between positions. There is nothing to mask.

---

## Q3 — Why does the output sequence length equal the query length, not the context length?

Walk through the shapes for one cross-attention head with `head_size = d`:

- `q = W_Q x`:       shape `(B, T_x, d)`  — one query per text position
- `k = W_K context`: shape `(B, T_c, d)`  — one key per image patch
- `v = W_V context`: shape `(B, T_c, d)`  — one value per image patch

Attention scores: `q @ k.T` → `(B, T_x, T_c)` — every query against every key.

After softmax: `(B, T_x, T_c)` — each of the `T_x` rows is a distribution over `T_c` image patches.

Output: `softmax(...) @ v` → `(B, T_x, T_c) @ (B, T_c, d)` → `(B, T_x, d)`.

The `T_c` dimension is summed over in the matrix multiplication (it's the contracted dimension). What remains is `T_x` — one output vector per query position. The context dimension determines *what information gets retrieved*, but the number of output tokens equals the number of queries, because we produce one updated representation for each querying position. The context is used but not preserved in the output count.

---

## Q4 — How to handle dimension mismatch between vision encoder and text decoder

If the vision encoder produces features with `n_embd_img` and the text decoder expects `n_embd_txt`, there are two standard approaches:

**Option 1 — Linear projection (Q-Former / adapter style).** Add a linear layer `nn.Linear(n_embd_img, n_embd_txt)` between the ViT output and the cross-attention keys/values. This projects image features into the text model's embedding space. Used by BLIP-2's Q-Former and many adapter-style multimodal models.

**Option 2 — Shared embedding dimension.** Design both models from the start to use the same `n_embd`. This requires no bridging layer, but constrains model sizing (you can't independently scale the vision and language components). Simpler for our project.

We used Option 2 (`n_embd = 128` for both), which is sufficient for the toy setting here.

---

## Q5 — Cross-attention visualisation: what did we observe?

The cross-attention heatmap shows text token positions (rows) versus image patch positions (columns), extracted from the last decoder block's first head after training on synthetic captions.

**What we observed.** For the trained model on synthetic "this is a <class>" captions, the attention is not completely uniform. Positions corresponding to the class word (e.g. the characters of "cat", "dog", etc.) show slightly stronger attention toward image patches compared to positions in the prefix "this is a" which is identical across all classes. The class-name positions appear to pull slightly more information from central image patches.

**Why it's not dramatically structured.** The synthetic dataset is simple — only 10 distinct captions, all of the same template, trained for a small number of steps. The model only needs to distinguish 10 class-specific patterns, not complex visual-linguistic grounding. Additionally, CIFAR-10 images at 32×32 resolution compressed into 4×4 patches give 64 patches of only 16 pixels each — not a lot of spatial detail. With real image-caption data (Flickr8k, COCO), and longer training, cross-attention maps would show much more interpretable structure: "dog" attending to the animal region, "blue sky" attending to upper patches, etc.

The key engineering verification is that the cross-attention weights are non-trivial (not perfectly uniform), the rows sum to 1, and the model's loss converged — confirming gradients are flowing through the cross-attention pathway from the text loss back through to the vision encoder.

---

## Q6 — Connection to a real multimodal model: Flamingo

**Flamingo (Alayrac et al., DeepMind 2022)** is the real-world model most architecturally similar to what we built in Task 4.

**What is the same:** Flamingo uses cross-attention to let text tokens attend to visual features from a frozen vision encoder. Each decoder block contains causal self-attention on text, then cross-attention to image features, then a feed-forward MLP — exactly the `DecoderBlock` structure we implemented. The core mechanism is identical.

**What is different:**
- *Scale:* Flamingo uses a 70B-parameter language model (Chinchilla) as the text decoder and a 435M-parameter NFNet as the vision encoder.
- *Frozen components:* Both the vision encoder and the language model are frozen; only the cross-attention layers and some adapters are trained — a parameter-efficient fine-tuning strategy.
- *In-context learning:* Flamingo conditions on interleaved image-text sequences at inference time, enabling few-shot captioning and VQA without retraining.
- *Real data:* Trained on LAION-400M image-text pairs and M3W (a web-scraped interleaved dataset).

What we built is Flamingo's architecture in miniature — the conceptual structure (causal self-attention + cross-attention onto vision + MLP, trained on paired image-text data) is the same. The difference is scale, training data, and engineering sophistication, not fundamental design.
