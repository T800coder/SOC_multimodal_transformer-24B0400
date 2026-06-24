"""
Task 1 — Part B: Single Self-Attention Head Language Model
Built on top of the bigram baseline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os

# ─── Hyperparameters ────────────────────────────────────────────────
BATCH_SIZE  = 32
BLOCK_SIZE  = 8
N_EMBD      = 32
HEAD_SIZE   = 32
TRAIN_STEPS = 5000
LR          = 1e-3
EVAL_EVERY  = 500
SEED        = 1337

torch.manual_seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ─── Data (same as bigram.py) ────────────────────────────────────────
DATA_PATH = 'task1/input.txt'
if not os.path.exists(DATA_PATH):
    import urllib.request
    os.makedirs('task1', exist_ok=True)
    url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    print(f'Downloading Tiny Shakespeare...')
    urllib.request.urlretrieve(url, DATA_PATH)

with open(DATA_PATH, 'r', encoding='utf-8') as f:
    text = f.read()

chars      = sorted(set(text))
vocab_size = len(chars)
stoi       = {ch: i for i, ch in enumerate(chars)}
itos       = {i: ch for ch, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join(itos[i] for i in l)

data       = torch.tensor(encode(text), dtype=torch.long)
n          = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]

def get_batch(split: str):
    d  = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
    x  = torch.stack([d[i:i+BLOCK_SIZE]   for i in ix])
    y  = torch.stack([d[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x.to(device), y.to(device)

# ─── Self-Attention Head ─────────────────────────────────────────────
class Head(nn.Module):
    """
    One causal self-attention head.

    For each query position t, we:
      1. Compute a dot product between q_t and every k_s (s <= t).
      2. Scale by 1/sqrt(d_k) to control variance.
      3. Apply causal mask (future positions → -inf → probability 0).
      4. Softmax → attention weights (distribution over past).
      5. Take weighted sum of values v_s.
    """
    def __init__(self, n_embd: int, head_size: int, block_size: int):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # register_buffer: not a parameter, but saved with the model and moved to device
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # Scaled dot-product attention scores
        # q @ k^T gives raw similarity; divide by sqrt(d_k) to keep variance stable
        wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)   # (B, T, T)

        # Causal mask: positions t cannot attend to s > t
        # Setting those scores to -inf makes them 0 after softmax
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))

        # Softmax along key dimension → attention weights
        wei = F.softmax(wei, dim=-1)   # (B, T, T), each row sums to 1

        # Weighted sum of values
        out = wei @ v   # (B, T, head_size)
        return out

# ─── Full Model ──────────────────────────────────────────────────────
class AttentionLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Token embedding: maps token id → n_embd-dim vector
        self.token_embedding    = nn.Embedding(vocab_size, N_EMBD)
        # Position embedding: maps position index → n_embd-dim vector
        self.position_embedding = nn.Embedding(BLOCK_SIZE, N_EMBD)
        # Single self-attention head
        self.attn_head = Head(N_EMBD, HEAD_SIZE, BLOCK_SIZE)
        # Project head output to vocabulary logits
        self.lm_head = nn.Linear(HEAD_SIZE, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)                              # (B, T, N_EMBD)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))  # (T, N_EMBD)
        x    = tok_emb + pos_emb                                         # (B, T, N_EMBD)
        x    = self.attn_head(x)                                         # (B, T, HEAD_SIZE)
        logits = self.lm_head(x)                                         # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        for _ in range(max_new_tokens):
            idx_cond         = idx[:, -BLOCK_SIZE:]          # truncate to block_size
            logits, _        = self(idx_cond)
            logits           = logits[:, -1, :]
            probs            = F.softmax(logits, dim=-1)
            idx_next         = torch.multinomial(probs, num_samples=1)
            idx              = torch.cat([idx, idx_next], dim=1)
        return idx

# ─── Training ────────────────────────────────────────────────────────
model = AttentionLanguageModel().to(device)
print(f'Attention model parameters: {sum(p.numel() for p in model.parameters()):,}')

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

@torch.no_grad()
def estimate_loss():
    model.eval()
    losses = {}
    for split in ('train', 'val'):
        ls = torch.zeros(50)
        for k in range(50):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            ls[k] = loss.item()
        losses[split] = ls.mean().item()
    model.train()
    return losses

print(f'\nTraining attention model ({TRAIN_STEPS} steps)...')
for step in range(TRAIN_STEPS):
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % EVAL_EVERY == 0 or step == TRAIN_STEPS - 1:
        losses = estimate_loss()
        print(f'  step {step:4d} | train {losses["train"]:.4f} | val {losses["val"]:.4f}')

# ─── Generate ─────────────────────────────────────────────────────────
model.eval()
context        = torch.zeros((1, 1), dtype=torch.long, device=device)
generated_ids  = model.generate(context, max_new_tokens=500)
sample         = decode(generated_ids[0].tolist())
print('\n─── ATTENTION MODEL SAMPLE (500 chars) ───')
print(sample[:500])
