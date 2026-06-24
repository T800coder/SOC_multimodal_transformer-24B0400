"""
Task 1 — Part A: Character-level Bigram Language Model
Trained on Tiny Shakespeare.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os

# ─── Hyperparameters ────────────────────────────────────────────────
BATCH_SIZE  = 32
BLOCK_SIZE  = 8
TRAIN_STEPS = 3000
LR          = 1e-2
EVAL_EVERY  = 500
SEED        = 1337

torch.manual_seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ─── Data ───────────────────────────────────────────────────────────
def load_data(path='task1/input.txt'):
    if not os.path.exists(path):
        import urllib.request
        os.makedirs('task1', exist_ok=True)
        url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
        print(f'Downloading Tiny Shakespeare from {url}...')
        urllib.request.urlretrieve(url, path)
        print('Downloaded.')
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

text = load_data()
print(f'Total characters: {len(text):,}')

# Vocabulary
chars      = sorted(set(text))
vocab_size = len(chars)
stoi       = {ch: i for i, ch in enumerate(chars)}
itos       = {i: ch for ch, i in stoi.items()}
print(f'Vocab size: {vocab_size} | chars: {"".join(chars)!r}')

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join(itos[i] for i in l)

# Train / val split
data = torch.tensor(encode(text), dtype=torch.long)
n    = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]

def get_batch(split: str):
    d      = train_data if split == 'train' else val_data
    ix     = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
    x      = torch.stack([d[i:i+BLOCK_SIZE]   for i in ix])
    y      = torch.stack([d[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x.to(device), y.to(device)

# ─── Model ──────────────────────────────────────────────────────────
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # embedding table: row i gives logits for next char given char i
        self.token_embedding = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx: (B, T)
        logits = self.token_embedding(idx)   # (B, T, vocab_size)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits     = logits[:, -1, :]              # last time step only
            probs      = F.softmax(logits, dim=-1)
            idx_next   = torch.multinomial(probs, num_samples=1)
            idx        = torch.cat([idx, idx_next], dim=1)
        return idx

# ─── Training ───────────────────────────────────────────────────────
model = BigramLanguageModel().to(device)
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

print(f'\nTraining Bigram model for {TRAIN_STEPS} steps on {device}...')
for step in range(TRAIN_STEPS):
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % EVAL_EVERY == 0 or step == TRAIN_STEPS - 1:
        losses = estimate_loss()
        print(f'  step {step:4d} | train {losses["train"]:.4f} | val {losses["val"]:.4f}')

# ─── Generate sample text ───────────────────────────────────────────
model.eval()
context = torch.zeros((1, 1), dtype=torch.long, device=device)
generated_ids = model.generate(context, max_new_tokens=500)
sample = decode(generated_ids[0].tolist())
print('\n─── BIGRAM SAMPLE (500 chars) ───')
print(sample[:500])

# Save sample
os.makedirs('task1', exist_ok=True)
bigram_sample = sample[:200]
