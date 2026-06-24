# Task 3 — Conceptual Writeup

**Name:** Ishitva Srivastava | **Roll No.:** 24B0400

---

## Q1 — CNN vs ViT on CIFAR-10: accuracy and architectural advantages

In our experiment, TinyCNN reached **68.5% best validation accuracy** after 10 epochs, while ViT reached **66.5%** over 30 epochs. The CNN converges faster and peaks higher on CIFAR-10 — a reasonable outcome given the respective inductive biases.

**Why CNN has the edge on small data.** Convolutional networks hard-code two extremely useful assumptions: (1) *locality* — nearby pixels are more likely to be related than distant ones, and (2) *translation equivariance* — a cat in the top-left corner produces the same features as a cat in the bottom-right. These assumptions are essentially always true for natural images, which means the CNN can generalise from CIFAR-10's 50,000 training images: it doesn't have to learn these facts, it gets them for free from the architecture.

**Why ViT needs more data.** The ViT treats the patch at grid position (0,0) and the patch at (7,7) symmetrically — they're just two tokens in a sequence. There is no built-in notion that adjacent patches are correlated, or that the same object appearing at a different position should be recognized the same way. ViT must learn these facts from data. When the training set is large enough (ImageNet-21k has 14 million images; JFT-300M has 300 million), ViT learns these spatial relationships from the statistics of natural images and ends up outperforming CNNs. On CIFAR-10's 50,000 images, it's at a disadvantage.

**Where ViT wins architecturally.** ViT naturally captures long-range dependencies — every patch can attend to every other patch in a single layer. A CNN needs many stacked layers to build up receptive fields large enough to relate distant spatial positions. For tasks where global context matters (e.g., identifying that an object is partially occluded by another object across the image), ViT's global attention is a natural fit.

---

## Q2 — Why patching is necessary (why not pixels directly?)

The core reason is computational: self-attention is O(T²) in sequence length. For a 32×32 image, each pixel is a spatial location, giving T = 32×32×3 = 3072 tokens (if we treat each channel separately) or T = 1024 (if we treat each pixel as a 3-vector). Attention over T=1024 tokens requires 1024² ≈ 1 million pairwise comparisons per layer, per batch. For a 224×224 image (ImageNet standard), this becomes ~50,000 tokens and 2.5 billion attention scores — completely infeasible.

Patches reduce T quadratically: with 4×4 patches on a 32×32 image, T = (32/4)² = 64 tokens. With 16×16 patches on a 224×224 image, T = 196 — comparable to a sentence of text.

There's also a representational argument. An individual pixel carries almost no information: a single red-channel value of 0.73 is meaningless without its neighbourhood context. A 4×4 patch, by contrast, encodes a small texture, edge, or colour blob — a meaningful visual primitive. Attending over patches is more like attending over meaningful visual words than over raw signal values.

---

## Q3 — Role of the CLS token

The CLS token is a learnable vector prepended to the sequence of patch tokens before the transformer blocks. Unlike patch tokens (which have semantic content from specific image regions), the CLS token starts as a generic "summary" slot with no spatial meaning. Over the course of the forward pass, it accumulates information from all patches through attention — every block lets the CLS token attend to every patch token, so by the final block it contains a weighted summary of the entire image.

The classification head reads from the CLS token's final representation rather than averaging over all patch tokens. There are two reasons this works well:

1. **Learnable aggregation.** The CLS token learns to attend to the most discriminative patches for classification. It isn't constrained to weigh all patches equally (as global average pooling would do) — it can selectively attend more to the object and less to the background.

2. **No positional bias.** Since CLS is prepended and all patches attend to it, it receives gradient signal from every position uniformly at initialisation, which makes it a stable aggregation point for the whole-image representation.

(Global average pooling over patch tokens is a valid alternative, as used in some ViT variants, and works almost equally well. The CLS approach is from the original paper and is good practice to implement.)

---

## Q4 — Why the causal mask is removed for ViT

In Task 2 (language model), the causal mask enforces a **temporal ordering**: position *t* must not see position *s > t* because during generation, future tokens don't exist yet. The model is autoregressive — it generates one token at a time and must not "cheat" by looking at tokens it hasn't produced yet. The mask is an architectural enforcement of this constraint.

In Task 3 (ViT image classification), there is no temporal ordering. Image patches exist simultaneously; there is no notion that patch (row 0, col 0) must not see patch (row 5, col 3). In fact, we want every patch to attend to every other patch — a bird's wing in the top-left corner is semantically related to the bird's tail in the bottom-right, and the model should be free to make that connection. Bidirectional attention is not just permitted but necessary for good image understanding.

If we accidentally kept the causal mask in ViT, patches in the sequence would only be able to attend to patches at earlier positions in the flattened grid (left-to-right, top-to-bottom). Patches near the end of the grid (bottom-right of image) would have full context, but patches near the start (top-left) would be nearly blind. The model would learn a bizarre asymmetric attention pattern with no spatial meaning, and performance would degrade.

---

## Q5 — What do positional embeddings encode for image patches?

For text, positional embeddings encode where in a left-to-right sequence a token appears — they give the model a signal about token order. For image patches, they encode something different: **spatial position in the 2D grid**.

Each of the 64 patch positions (in our 8×8 grid) has a unique learned embedding vector. The model needs these because the same patch token (say, a "sky" patch) has different meaning depending on where in the image it came from — a sky patch at the top of the image vs. at the bottom carries different implications (top sky → background; bottom sky might be water reflection). Without positional embeddings, two "sky" patches at different positions would be indistinguishable to the model, even though their spatial relationships to other patches are completely different.

Importantly, the learned 1D positional embeddings don't explicitly encode 2D coordinates — they learn a 1D index for the flattened patch sequence. Despite this, the ViT paper found that the model implicitly learns 2D similarity structure: position embedding vectors for patches in the same row or column become more similar after training. The model discovers the grid structure from data.

---

## Q6 — What was hardest? What clicked unexpectedly?

The hardest part was implementing patching correctly the first time. The Conv2d trick (using `kernel_size=patch_size, stride=patch_size`) is elegant but non-obvious — it took careful shape tracking to convince myself that `(B, 3, 32, 32) → conv → (B, n_embd, 8, 8) → flatten(2) → transpose(1,2) → (B, 64, n_embd)` was actually doing what I thought. Once I verified both the manual unfold-permute-flatten approach and the Conv2d approach gave the same result (up to the linear projection), it snapped into place.

What clicked unexpectedly was the qualitative lesson from the ablation: the CNN converged in 10 epochs to ~68%, while ViT took 30 epochs to reach a similar number. Watching the ViT's validation curve slowly creep up made the "ViT needs more data/epochs" principle viscerally clear — CNN hit ~68.5% in 10 epochs while ViT needed all 30 epochs to reach ~66.5%.
