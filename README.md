# SOC_multimodal_transformer-24B0400

**Name:** Ishitva Srivastava  
**Roll No.:** 24B0400  
**Project:** Vision Meets Language — Building a Multimodal Transformer from Scratch  
**Programme:** Seasons of Code, IIT Bombay  

---

## What this project builds

A Vision-Language Model (VLM) constructed entirely from scratch in PyTorch — no `nn.MultiheadAttention`, no `nn.TransformerEncoderLayer`, no wrappers. Every component (self-attention, multi-head attention, cross-attention, LayerNorm, positional embeddings, patch embedding, residual blocks) is hand-coded and hand-derivable.

The final architecture (Tasks 0–4): a ViT image encoder wired to a causal decoder via cross-attention, trained on synthetic image-caption pairs. Exactly the structure of Flamingo, in miniature.

---

## Repository Structure

```
SOC_multimodal_transformer-24B0400/
│
├── task0/
│   ├── tensors.ipynb          # 6 tensor warmup problems (masked mean, softmax, einsum,
│   │                          #   causal mask, LayerNorm, manual gradients)
│   └── paper_response.md      # Response to "Attention Is All You Need" Vaswani et al. 2017
│
├── task1/
│   ├── bigram.py              # Character-level bigram LM on Tiny Shakespeare
│   ├── attention.py           # Bigram + single self-attention Head from scratch
│   ├── samples.txt            # Generated text: bigram vs attention model
│   └── writeup.md             # Conceptual questions: sqrt(d_k), Q/K/V, causal mask
│
├── task2/
│   ├── transformer.py         # Full decoder-only transformer: MHA + FFN + Block + ablations
│   ├── math.tex               # LaTeX: full attention gradient derivation (∂A/∂V, Jacobian, ∂A/∂Q)
│   ├── math.pdf               # Compiled PDF of derivations
│   ├── ablation_plot.png      # 3 training curves: baseline vs no-residuals vs no-LayerNorm
│   ├── samples.txt            # 300-char generated text from trained 4-block transformer
│   └── writeup.md             # MLP role, pre-norm, ablation analysis
│
├── task3/
│   ├── images_as_tensors.ipynb  # MNIST + CIFAR-10 exploration, DataLoader shapes, channel conventions
│   ├── cnn_baseline.py          # TinyCNN: 3 Conv2d + BN + Dropout on CIFAR-10 (~68.5% val acc)
│   ├── vit.py                   # ViT from scratch: patch embed (Conv2d trick), CLS token,
│   │                            #   learned pos embeddings, bidirectional attention blocks (~66.5%)
│   ├── cnn_curves.png           # CNN training/val accuracy + loss curves
│   ├── comparison_plot.png      # CNN vs ViT validation accuracy on same axes
│   └── writeup.md               # Patching rationale, CLS token, causal mask removal, inductive bias
│
└── task4/
    ├── cross_attention_toy.ipynb  # CrossAttentionHead shape verification + toy learning demo
    ├── multimodal.py              # ViTEncoder + DecoderBlock (self-attn → cross-attn → MLP)
    │                              #   + MultimodalModel, trained on synthetic CIFAR-10 captions
    ├── training_curve.png         # Loss curve: multimodal model on synthetic captioning task
    ├── attention_viz.png          # Cross-attention heatmap: text tokens × image patches
    ├── samples.txt                # Model outputs per CIFAR-10 class
    └── writeup.md                 # Self vs cross-attention, causal masking logic, shape walkthrough,
                                   #   Flamingo connection
```

---

## Key Design Decisions

| Choice | Rationale |
|---|---|
| Pre-norm (`x + LN(x)`) | Cleaner gradient highway through residual paths; standard in modern LLMs |
| Head-size = n_embd // n_head | Keeps total MHA output = n_embd; no projection mismatch |
| Conv2d patch embedding | `kernel_size=patch_size, stride=patch_size` folds patching + linear projection in one op |
| Bidirectional attention in ViT | No temporal ordering in images; every patch should see every other |
| Shared n_embd=128 for ViT + decoder | Avoids projection layer; simplest multimodal bridge for toy task |

---

## Midterm Progress (Tasks 0–4 complete)

- **Task 0:** Environment ✓ | Tensor warmup (6 problems) ✓ | Paper reading ✓  
- **Task 1:** Bigram LM (loss ~2.5) ✓ | Single attention head ✓ | Writeup ✓  
- **Task 2:** Multi-head attention ✓ | Full 4-block decoder ✓ | Gradient derivation (LaTeX PDF) ✓ | Ablation study ✓  
- **Task 3:** Images as tensors ✓ | TinyCNN ~68.5% ✓ | ViT ~66.5% ✓ | Comparison plot ✓  
- **Task 4:** Cross-attention toy ✓ | Multimodal model (ViT encoder + causal decoder + cross-attn) ✓ | Attention viz ✓

**Next:** Task 5 (InfoNCE / contrastive loss), Task 6 (Flickr8k training).
