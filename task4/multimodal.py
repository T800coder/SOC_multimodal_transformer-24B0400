"""
Task 4 — Part C: Multimodal Model with Cross-Attention.

Architecture:
  - ViT encoder (no classification head) → image patch embeddings
  - Text decoder (Task 2 transformer) with an extra cross-attention sub-layer
    per block: text tokens query over image patch embeddings
  - Trained on synthetic paired data: CIFAR-10 images + "this is a <class>" captions

DecoderBlock sub-layers (in order):
  1. Causal self-attention (text attends to past text)
  2. Cross-attention     (text queries → image keys/values, no causal mask)
  3. Feed-forward MLP
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ─── Hyperparameters ────────────────────────────────────────────────
N_EMBD       = 128
N_HEAD       = 4
N_LAYER      = 4
BLOCK_SIZE   = 32    # max caption length
PATCH_SIZE   = 4
IMG_SIZE     = 32
DROPOUT      = 0.1
BATCH_SIZE   = 64
TRAIN_STEPS  = 3000
LR           = 3e-4
EVAL_EVERY   = 300
SEED         = 42

torch.manual_seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {device}')

# ─── Vocabulary (character-level) ────────────────────────────────────
CLASSES = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')
CAPTIONS = [f'this is a {c}' for c in CLASSES]   # 10 templates

all_text  = ' '.join(CAPTIONS)
chars     = sorted(set(all_text))
vocab_size = len(chars)
stoi       = {c: i for i, c in enumerate(chars)}
itos       = {i: c for c, i in stoi.items()}
encode     = lambda s: [stoi[c] for c in s]
decode     = lambda l: ''.join(itos[i] for i in l)

# Encode all captions and pad to BLOCK_SIZE
def make_caption_tensor(class_idx: int) -> torch.Tensor:
    ids = encode(CAPTIONS[class_idx])
    # pad with last char
    ids = ids[:BLOCK_SIZE]
    ids += [ids[-1]] * (BLOCK_SIZE - len(ids))
    return torch.tensor(ids, dtype=torch.long)

CAPTION_TENSORS = torch.stack([make_caption_tensor(i) for i in range(len(CLASSES))])
print(f'Vocab size: {vocab_size} | Example caption: {CAPTIONS[0]!r}')

# ─── CIFAR-10 Dataset ────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])
cifar = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
loader = torch.utils.data.DataLoader(cifar, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

def get_multimodal_batch():
    """Return (images, input_ids, target_ids) for one batch."""
    imgs, labels = next(iter(loader))
    imgs   = imgs.to(device)
    labels = labels.to(device)
    # For each image in batch, get its caption
    capts  = CAPTION_TENSORS[labels].to(device)  # (B, BLOCK_SIZE)
    x_text = capts[:, :-1]                        # input: all but last token
    y_text = capts[:, 1:]                         # target: all but first token
    return imgs, x_text, y_text

# ─── Building Blocks ─────────────────────────────────────────────────

class HeadCausal(nn.Module):
    """Causal self-attention head (same as Task 2)."""
    def __init__(self, n_embd, head_size, block_size, dropout=0.0):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x); q = self.query(x); v = self.value(x)
        wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = self.dropout(F.softmax(wei, dim=-1))
        return wei @ v


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        head_size  = n_embd // n_head
        self.heads = nn.ModuleList([
            HeadCausal(n_embd, head_size, block_size, dropout) for _ in range(n_head)
        ])
        self.proj    = nn.Linear(n_head * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))


class CrossAttentionHead(nn.Module):
    """
    Single cross-attention head.
    Queries come from text (x), keys and values from image features (context).
    No causal mask — text can see all image patches simultaneously.
    """
    def __init__(self, n_embd: int, head_size: int):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        x:       (B, T_x, C)  — text token sequence (queries)
        context: (B, T_c, C)  — image patch features (keys and values)
        returns: (B, T_x, head_size)  — same length as text
        """
        q = self.query(x)          # (B, T_x, head_size)
        k = self.key(context)      # (B, T_c, head_size)
        v = self.value(context)    # (B, T_c, head_size)
        # Attention scores: every text position against every image patch
        wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)  # (B, T_x, T_c)
        # No causal mask: text can see all patches at once
        wei = F.softmax(wei, dim=-1)                            # (B, T_x, T_c)
        return wei @ v                                          # (B, T_x, head_size)


class MultiHeadCrossAttention(nn.Module):
    """Multi-head cross-attention (queries=text, keys/values=image)."""
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        head_size  = n_embd // n_head
        self.heads = nn.ModuleList([
            CrossAttentionHead(n_embd, head_size) for _ in range(n_head)
        ])
        self.proj    = nn.Linear(n_head * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x, context) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout),
        )
    def forward(self, x): return self.net(x)


class DecoderBlock(nn.Module):
    """
    Full decoder block with three sub-layers:
      1. Causal self-attention (text → text, past only)
      2. Cross-attention       (text → image, all patches)
      3. MLP                   (position-wise nonlinear transform)
    """
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        self.self_attn  = MultiHeadSelfAttention(n_embd, n_head, block_size, dropout)
        self.cross_attn = MultiHeadCrossAttention(n_embd, n_head, dropout)
        self.ffn        = FeedForward(n_embd, dropout)
        self.ln1        = nn.LayerNorm(n_embd)
        self.ln2        = nn.LayerNorm(n_embd)
        self.ln3        = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.ln1(x))                          # causal
        x = x + self.cross_attn(self.ln2(x), image_features)         # not causal
        x = x + self.ffn(self.ln3(x))
        return x


# ─── ViT Encoder (no classification head) ────────────────────────────

class HeadBidirectional(nn.Module):
    def __init__(self, n_embd, head_size, dropout=0.0):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x); q = self.query(x); v = self.value(x)
        wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
        wei = self.dropout(F.softmax(wei, dim=-1))
        return wei @ v


class VitEncoderBlock(nn.Module):
    def __init__(self, n_embd, n_head, dropout=0.0):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([HeadBidirectional(n_embd, head_size, dropout) for _ in range(n_head)])
        self.proj = nn.Linear(n_head * head_size, n_embd)
        self.ffn = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd); self.ln2 = nn.LayerNorm(n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out = self.dropout(self.proj(torch.cat([h(self.ln1(x)) for h in self.heads], -1)))
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x


class ViTEncoder(nn.Module):
    """ViT backbone — outputs patch token sequence (no classification head)."""
    def __init__(self, img_size=IMG_SIZE, patch_size=PATCH_SIZE,
                 in_chans=3, n_embd=N_EMBD, n_head=N_HEAD, n_layer=4, dropout=DROPOUT):
        super().__init__()
        num_patches     = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_chans, n_embd, kernel_size=patch_size, stride=patch_size)
        self.cls_token   = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.pos_embed   = nn.Parameter(torch.zeros(1, num_patches + 1, n_embd))
        self.blocks      = nn.ModuleList([VitEncoderBlock(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.norm        = nn.LayerNorm(n_embd)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)   # (B, 1+num_patches, n_embd)


# ─── Full Multimodal Model ────────────────────────────────────────────

class MultimodalModel(nn.Module):
    """
    Image + text → next token prediction.
    Vision encoder processes the image.
    Text decoder cross-attends to image features at every layer.
    """
    def __init__(self, vocab_size_: int, n_embd_: int = N_EMBD, n_head_: int = N_HEAD,
                 n_layer_: int = N_LAYER, block_size_: int = BLOCK_SIZE,
                 img_size_: int = IMG_SIZE, patch_size_: int = PATCH_SIZE,
                 dropout_: float = DROPOUT):
        super().__init__()
        self.block_size   = block_size_
        self.vision_enc   = ViTEncoder(img_size_, patch_size_, 3, n_embd_, n_head_, n_layer_, dropout_)
        self.token_embed  = nn.Embedding(vocab_size_, n_embd_)
        self.pos_embed    = nn.Embedding(block_size_, n_embd_)
        self.blocks       = nn.ModuleList([
            DecoderBlock(n_embd_, n_head_, block_size_, dropout_) for _ in range(n_layer_)
        ])
        self.ln_final     = nn.LayerNorm(n_embd_)
        self.lm_head      = nn.Linear(n_embd_, vocab_size_)

    def forward(self, image: torch.Tensor, text_ids: torch.Tensor,
                targets: torch.Tensor = None):
        # Encode image once
        image_feats = self.vision_enc(image)    # (B, 1+num_patches, n_embd)

        # Embed text
        B, T = text_ids.shape
        tok  = self.token_embed(text_ids)
        pos  = self.pos_embed(torch.arange(T, device=text_ids.device))
        x    = tok + pos                        # (B, T, n_embd)

        # Decoder blocks: self-attend over text + cross-attend to image
        for blk in self.blocks:
            x = blk(x, image_feats)

        x      = self.ln_final(x)
        logits = self.lm_head(x)               # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    @torch.no_grad()
    def generate_caption(self, image: torch.Tensor, max_new_tokens: int = 20,
                         start_token: int = 0) -> str:
        """Generate a caption token-by-token given an image."""
        self.eval()
        image_feats = self.vision_enc(image.unsqueeze(0) if image.dim() == 3 else image)
        idx = torch.tensor([[start_token]], device=image.device)
        for _ in range(max_new_tokens):
            idx_cond   = idx[:, -self.block_size:]
            B, T       = idx_cond.shape
            tok        = self.token_embed(idx_cond)
            pos        = self.pos_embed(torch.arange(T, device=idx_cond.device))
            x          = tok + pos
            for blk in self.blocks:
                x = blk(x, image_feats)
            x          = self.ln_final(x)
            logits     = self.lm_head(x[:, -1, :])
            probs      = F.softmax(logits, dim=-1)
            idx_next   = torch.multinomial(probs, 1)
            idx        = torch.cat([idx, idx_next], dim=1)
        return decode(idx[0, 1:].tolist())

    def get_cross_attention_weights(self, image: torch.Tensor, text_ids: torch.Tensor,
                                     block_idx: int = -1):
        """Extract cross-attention weights from a specific decoder block."""
        image_feats = self.vision_enc(image)
        B, T = text_ids.shape
        x = self.token_embed(text_ids) + self.pos_embed(torch.arange(T, device=text_ids.device))

        target = block_idx if block_idx >= 0 else len(self.blocks) + block_idx
        attn_weights = None

        for i, blk in enumerate(self.blocks):
            x = x + blk.self_attn(blk.ln1(x))
            if i == target:
                # Extract weights from first cross-attention head
                x_norm = blk.ln2(x)
                head   = blk.cross_attn.heads[0]
                q = head.query(x_norm)
                k = head.key(image_feats)
                wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
                attn_weights = F.softmax(wei, dim=-1).detach()
            x = x + blk.cross_attn(blk.ln2(x), image_feats)
            x = x + blk.ffn(blk.ln3(x))

        return attn_weights   # (B, T_x, T_c)


# ─── Training ────────────────────────────────────────────────────────
model = MultimodalModel(vocab_size).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f'Multimodal model parameters: {n_params:,}')

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
train_losses, step_hist = [], []

print(f'\nTraining on synthetic CIFAR-10 captions ({TRAIN_STEPS} steps)...')
model.train()
data_iter = iter(loader)

for step in range(TRAIN_STEPS):
    try:
        imgs, labels = next(data_iter)
    except StopIteration:
        data_iter = iter(loader)
        imgs, labels = next(data_iter)

    imgs   = imgs.to(device)
    capts  = CAPTION_TENSORS[labels].to(device)
    x_text = capts[:, :-1]
    y_text = capts[:, 1:]

    _, loss = model(imgs, x_text, y_text)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % EVAL_EVERY == 0 or step == TRAIN_STEPS - 1:
        train_losses.append(loss.item())
        step_hist.append(step)
        print(f'  step {step:4d} | loss {loss.item():.4f}')

# ─── Training Curve ──────────────────────────────────────────────────
os.makedirs('task4', exist_ok=True)
plt.figure(figsize=(8, 4))
plt.plot(step_hist, train_losses, 'b-o', markersize=4)
plt.xlabel('Training Step'); plt.ylabel('Cross-Entropy Loss')
plt.title('Task 4 Multimodal Model — Training Loss')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('task4/training_curve.png', dpi=150, bbox_inches='tight')
print('Training curve saved.')

# ─── Samples ─────────────────────────────────────────────────────────
model.eval()
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])
cifar_test = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform_test)

start_tok = stoi['t']   # 't' for "this"
samples_text = []
with open('task4/samples.txt', 'w') as f:
    f.write('=== Task 4 Multimodal Model — Sample Captions ===\n\n')
    for class_idx in range(10):
        # Find first image of this class
        for img, lbl in cifar_test:
            if lbl == class_idx:
                break
        gen = model.generate_caption(img.to(device), max_new_tokens=25, start_token=start_tok)
        true_cap = CAPTIONS[class_idx]
        line = f'Class: {CLASSES[class_idx]:8s} | True: {true_cap!r:24s} | Generated: {gen!r}'
        f.write(line + '\n')
        samples_text.append(line)
        print(line)

# ─── Cross-Attention Visualisation ───────────────────────────────────
# Use one test image and its caption
test_img, test_lbl = cifar_test[0]
test_img_t = test_img.unsqueeze(0).to(device)
test_cap_t = CAPTION_TENSORS[test_lbl].unsqueeze(0).to(device)

with torch.no_grad():
    attn_w = model.get_cross_attention_weights(test_img_t, test_cap_t[:, :-1], block_idx=-1)
    # attn_w: (1, T_x, T_c) where T_c = 1 + num_patches = 65

if attn_w is not None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Original image
    img_display = test_img.permute(1, 2, 0).numpy()
    img_display = (img_display - img_display.min()) / (img_display.max() - img_display.min())
    axes[0].imshow(img_display)
    axes[0].set_title(f'Input: {CLASSES[test_lbl]}')
    axes[0].axis('off')

    # Heatmap of cross-attention: T_x (text positions) × T_c (image patches)
    attn_np = attn_w[0].cpu().numpy()   # (T_x, T_c)
    caption_chars = [itos.get(i, '?') for i in test_cap_t[0, :-1].cpu().tolist()]
    im = axes[1].imshow(attn_np[:, 1:], cmap='hot', aspect='auto')  # skip CLS token column
    axes[1].set_xlabel('Image Patch Index', fontsize=10)
    axes[1].set_ylabel('Text Position', fontsize=10)
    axes[1].set_title(f'Cross-Attention: Text → Image Patches\n(Last Decoder Block, Head 0)', fontsize=10)
    axes[1].set_yticks(range(len(caption_chars)))
    axes[1].set_yticklabels(caption_chars, fontsize=7)
    plt.colorbar(im, ax=axes[1])
    plt.tight_layout()
    plt.savefig('task4/attention_viz.png', dpi=150, bbox_inches='tight')
    print('Attention visualisation saved to task4/attention_viz.png')

print('\nTask 4 complete.')
