"""
Task 2 — Full Transformer Decoder: Multi-Head Attention, Blocks, Ablations.

Architecture:
  - Token embedding + position embedding
  - N_LAYER transformer blocks, each containing:
      - Pre-LayerNorm + Multi-Head Self-Attention (causal)
      - Pre-LayerNorm + FeedForward MLP
      - Residual connections around both
  - Final LayerNorm
  - Linear LM head

Ablations exposed via constructor flags.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import urllib.request

# ─── Hyperparameters ────────────────────────────────────────────────
BATCH_SIZE  = 64
BLOCK_SIZE  = 64
N_EMBD      = 128
N_HEAD      = 4
N_LAYER     = 4
DROPOUT     = 0.2
LR          = 3e-4
TRAIN_STEPS = 5000
EVAL_EVERY  = 250
SEED        = 1337

torch.manual_seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {device}')

# ─── Data ───────────────────────────────────────────────────────────
DATA_PATH = 'task1/input.txt'
if not os.path.exists(DATA_PATH):
    os.makedirs('task1', exist_ok=True)
    url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    print('Downloading Tiny Shakespeare...')
    urllib.request.urlretrieve(url, DATA_PATH)

with open(DATA_PATH, 'r', encoding='utf-8') as f:
    text = f.read()

chars      = sorted(set(text))
vocab_size = len(chars)
stoi       = {ch: i for i, ch in enumerate(chars)}
itos       = {i: ch for ch, i in stoi.items()}
encode     = lambda s: [stoi[c] for c in s]
decode     = lambda l: ''.join(itos[i] for i in l)

data       = torch.tensor(encode(text), dtype=torch.long)
n          = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split: str):
    d  = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
    x  = torch.stack([d[i:i+BLOCK_SIZE]     for i in ix])
    y  = torch.stack([d[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x.to(device), y.to(device)

# ─── Model Components ────────────────────────────────────────────────

class Head(nn.Module):
    """Single causal self-attention head."""
    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # Scaled dot-product attention
        wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        return wei @ v   # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention: run n_head heads in parallel, concat, project."""
    def __init__(self, n_embd: int, n_head: int, head_size: int,
                 block_size: int, dropout: float = 0.0):
        super().__init__()
        self.heads = nn.ModuleList([
            Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)
        ])
        self.proj    = nn.Linear(n_head * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Concatenate outputs of all heads along the channel dimension
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, n_head*head_size)
        return self.dropout(self.proj(out))                   # (B, T, n_embd)


class FeedForward(nn.Module):
    """Position-wise MLP: expand 4x, activate, project back, dropout."""
    def __init__(self, n_embd: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """
    One transformer decoder block.
    Pre-norm variant: LayerNorm is applied before each sub-layer.
    Residual connections wrap each sub-layer.

    Ablation flags:
        use_residuals: if False, removes the x + ... (ablation variant 2)
        use_layernorm: if False, removes LayerNorms  (ablation variant 3)
    """
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0,
                 use_residuals: bool = True, use_layernorm: bool = True):
        super().__init__()
        head_size = n_embd // n_head
        self.attn = MultiHeadAttention(n_embd, n_head, head_size, block_size, dropout)
        self.ffn  = FeedForward(n_embd, dropout)
        self.ln1  = nn.LayerNorm(n_embd) if use_layernorm else nn.Identity()
        self.ln2  = nn.LayerNorm(n_embd) if use_layernorm else nn.Identity()
        self.use_residuals = use_residuals

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residuals:
            x = x + self.attn(self.ln1(x))   # residual around attention
            x = x + self.ffn(self.ln2(x))    # residual around MLP
        else:
            x = self.attn(self.ln1(x))        # ablation: no residual
            x = self.ffn(self.ln2(x))
        return x


class TransformerDecoder(nn.Module):
    """
    Decoder-only transformer for character-level language modelling.
    
    Args:
        use_residuals: toggle residual connections (ablation 2)
        use_layernorm: toggle LayerNorm           (ablation 3)
    """
    def __init__(self, vocab_size: int, n_embd: int = N_EMBD, n_head: int = N_HEAD,
                 n_layer: int = N_LAYER, block_size: int = BLOCK_SIZE,
                 dropout: float = DROPOUT,
                 use_residuals: bool = True, use_layernorm: bool = True):
        super().__init__()
        self.block_size = block_size
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head, block_size, dropout, use_residuals, use_layernorm)
            for _ in range(n_layer)
        ])
        self.ln_final = nn.LayerNorm(n_embd)
        self.lm_head  = nn.Linear(n_embd, vocab_size)

        # Weight tying and better initialisation
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x       = tok_emb + pos_emb                    # (B, T, n_embd)
        x       = self.blocks(x)
        x       = self.ln_final(x)
        logits  = self.lm_head(x)                      # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond       = idx[:, -self.block_size:]
            logits, _      = self(idx_cond)
            logits         = logits[:, -1, :]
            probs          = F.softmax(logits, dim=-1)
            idx_next       = torch.multinomial(probs, num_samples=1)
            idx            = torch.cat([idx, idx_next], dim=1)
        return idx


# ─── Training and Evaluation ─────────────────────────────────────────

@torch.no_grad()
def estimate_loss(model, n_batches: int = 100) -> dict:
    model.eval()
    losses = {}
    for split in ('train', 'val'):
        ls = torch.zeros(n_batches)
        for k in range(n_batches):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            ls[k] = loss.item()
        losses[split] = ls.mean().item()
    model.train()
    return losses


def train_model(label: str, use_residuals: bool = True, use_layernorm: bool = True,
                steps: int = TRAIN_STEPS) -> tuple:
    """Train one model variant, return (train_losses, val_losses) lists."""
    model = TransformerDecoder(
        vocab_size, use_residuals=use_residuals, use_layernorm=use_layernorm
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'\n[{label}] Parameters: {n_params:,}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    train_hist, val_hist, step_hist = [], [], []

    for step in range(steps):
        xb, yb = get_batch('train')
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping
        optimizer.step()

        if step % EVAL_EVERY == 0 or step == steps - 1:
            losses = estimate_loss(model, n_batches=50)
            train_hist.append(losses['train'])
            val_hist.append(losses['val'])
            step_hist.append(step)
            print(f'  step {step:5d} | train {losses["train"]:.4f} | val {losses["val"]:.4f}')

    return model, step_hist, train_hist, val_hist


# ─── Run All Three Variants ──────────────────────────────────────────
print('=' * 60)
print('VARIANT 1: Baseline (residuals + LayerNorm)')
m_base, s_base, tl_base, vl_base = train_model('Baseline')

print('=' * 60)
print('VARIANT 2: No Residual Connections')
m_nores, s_nores, tl_nores, vl_nores = train_model(
    'No Residuals', use_residuals=False, use_layernorm=True
)

print('=' * 60)
print('VARIANT 3: No LayerNorm')
m_noln, s_noln, tl_noln, vl_noln = train_model(
    'No LayerNorm', use_residuals=True, use_layernorm=False
)

# ─── Ablation Plot ───────────────────────────────────────────────────
os.makedirs('task2', exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, hists, title in zip(
    axes,
    [(tl_base, tl_nores, tl_noln), (vl_base, vl_nores, vl_noln)],
    ['Training Loss', 'Validation Loss']
):
    ax.plot(s_base,  hists[0], 'b-',  lw=2,   label='Baseline')
    ax.plot(s_nores, hists[1], 'r--', lw=2,   label='No Residuals')
    ax.plot(s_noln,  hists[2], 'g:',  lw=2.5, label='No LayerNorm')
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Cross-Entropy Loss', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

plt.suptitle('Task 2 Ablation Study — Transformer Decoder on Tiny Shakespeare',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('task2/ablation_plot.png', dpi=150, bbox_inches='tight')
print('\nAblation plot saved to task2/ablation_plot.png')

# ─── Generate Samples ────────────────────────────────────────────────
m_base.eval()
context       = torch.zeros((1, 1), dtype=torch.long, device=device)
generated_ids = m_base.generate(context, max_new_tokens=400)
sample_text   = decode(generated_ids[0].tolist())

os.makedirs('task2', exist_ok=True)
with open('task2/samples.txt', 'w') as f:
    f.write('=== Task 2 Transformer Decoder Sample (300 chars) ===\n\n')
    f.write(sample_text[:300])
    f.write('\n')

print('\n─── TRANSFORMER SAMPLE (300 chars) ───')
print(sample_text[:300])
