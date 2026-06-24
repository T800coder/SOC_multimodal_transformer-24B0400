"""
Task 3 — Part E: Vision Transformer (ViT) from Scratch on CIFAR-10.

Key architectural differences from Task 2 transformer:
  - Input is image patches (via Conv2d trick), not text tokens
  - CLS token prepended for classification
  - No causal mask — bidirectional attention (every patch attends to every other)
  - Learned 1D positional embeddings over patch grid + CLS position
  - Classification head reads from CLS token only
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os

# ─── Hyperparameters ────────────────────────────────────────────────
IMG_SIZE    = 32
PATCH_SIZE  = 4
IN_CHANS    = 3
NUM_CLASSES = 10
N_EMBD      = 192
N_HEAD      = 6
N_LAYER     = 6
DROPOUT     = 0.1
BATCH_SIZE  = 128
EPOCHS      = 30
LR          = 3e-4
SEED        = 42

torch.manual_seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {device}')

# ─── Data ───────────────────────────────────────────────────────────
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])
transform_val = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

train_dataset = torchvision.datasets.CIFAR10(
    root='./data', train=True,  download=True, transform=transform_train)
val_dataset   = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform_val)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = torch.utils.data.DataLoader(
    val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

# ─── Bidirectional Attention Head (no causal mask) ──────────────────
class HeadBidirectional(nn.Module):
    """Self-attention head WITHOUT causal masking (for ViT)."""
    def __init__(self, n_embd: int, head_size: int, dropout: float = 0.0):
        super().__init__()
        self.key     = nn.Linear(n_embd, head_size, bias=False)
        self.query   = nn.Linear(n_embd, head_size, bias=False)
        self.value   = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)  # (B, T, T)
        # No masking: every patch attends to every other patch
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        return wei @ v   # (B, T, head_size)


class MultiHeadAttentionBidirectional(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        head_size  = n_embd // n_head
        self.heads = nn.ModuleList([
            HeadBidirectional(n_embd, head_size, dropout) for _ in range(n_head)
        ])
        self.proj    = nn.Linear(n_head * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),                          # GELU instead of ReLU — standard in ViT
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class BlockBidirectional(nn.Module):
    """Transformer block WITHOUT causal mask. For ViT."""
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        self.attn = MultiHeadAttentionBidirectional(n_embd, n_head, dropout)
        self.ffn  = FeedForward(n_embd, dropout)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ─── Vision Transformer ──────────────────────────────────────────────
class ViT(nn.Module):
    """
    Vision Transformer for image classification.
    
    Pipeline:
      1. Patch embedding via Conv2d (kernel=stride=patch_size)
      2. Prepend CLS token
      3. Add learned positional embeddings
      4. N_LAYER bidirectional transformer blocks
      5. Final LayerNorm
      6. Linear head reading from CLS token only
    """
    def __init__(self, img_size: int = IMG_SIZE, patch_size: int = PATCH_SIZE,
                 in_chans: int = IN_CHANS, num_classes: int = NUM_CLASSES,
                 n_embd: int = N_EMBD, n_head: int = N_HEAD,
                 n_layer: int = N_LAYER, dropout: float = DROPOUT):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        print(f'ViT: {img_size}x{img_size} image → {num_patches} patches '
              f'of {patch_size}x{patch_size} pixels each')

        # Patch embedding: Conv2d with kernel=stride=patch_size
        # Input (B,3,32,32) → (B, n_embd, 8, 8) → flatten → (B, 64, n_embd)
        self.patch_embed = nn.Conv2d(
            in_chans, n_embd, kernel_size=patch_size, stride=patch_size
        )

        # Learnable [CLS] token: one vector prepended to every sequence
        self.cls_token = nn.Parameter(torch.zeros(1, 1, n_embd))

        # Learned 1D position embeddings: num_patches + 1 (for CLS)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, n_embd))

        self.dropout = nn.Dropout(dropout)

        # Transformer blocks (bidirectional — no causal mask)
        self.blocks = nn.ModuleList([
            BlockBidirectional(n_embd, n_head, dropout) for _ in range(n_layer)
        ])

        self.norm = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, num_classes)

        # Initialise weights
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)

        # Step 1: Patchify + linear projection
        x = self.patch_embed(x)              # (B, n_embd, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)    # (B, num_patches, n_embd)

        # Step 2: Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)   # (B, 1, n_embd)
        x   = torch.cat([cls, x], dim=1)          # (B, 1+num_patches, n_embd)

        # Step 3: Add positional embeddings
        x = x + self.pos_embed               # broadcasts over batch
        x = self.dropout(x)

        # Step 4: Transformer blocks
        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)

        # Step 5: Classify from CLS token (index 0)
        cls_final = x[:, 0]                  # (B, n_embd)
        return self.head(cls_final)          # (B, num_classes)

    def get_attention_weights(self, x: torch.Tensor, block_idx: int = -1):
        """Extract attention weights from specified block (for visualisation)."""
        B = x.size(0)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed

        target_idx = block_idx if block_idx >= 0 else len(self.blocks) + block_idx
        attn_weights = None

        for i, blk in enumerate(self.blocks):
            if i == target_idx:
                # Manually extract weights from first head of this block
                ln1_out = blk.ln1(x)
                head    = blk.attn.heads[0]
                k = head.key(ln1_out)
                q = head.query(ln1_out)
                wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
                attn_weights = torch.softmax(wei, dim=-1).detach()
            x = blk(x)

        return attn_weights   # (B, T, T)


# ─── Training ────────────────────────────────────────────────────────
model = ViT().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f'ViT parameters: {n_params:,}')

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

train_accs_vit, val_accs_vit = [], []

for epoch in range(EPOCHS):
    # ── Train ──
    model.train()
    correct, total = 0, 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss   = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        correct += (logits.argmax(1) == y).sum().item()
        total   += y.size(0)
    scheduler.step()

    # ── Validate ──
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            val_correct += (model(x).argmax(1) == y).sum().item()
            val_total   += y.size(0)
    val_acc = val_correct / val_total
    train_accs_vit.append(correct / total)
    val_accs_vit.append(val_acc)
    print(f'Epoch {epoch+1:2d}/{EPOCHS} | train_acc={train_accs_vit[-1]:.4f} | val_acc={val_acc:.4f}')

print(f'\nBest ViT val accuracy: {max(val_accs_vit):.4f}')

# ─── Save results for comparison plot ────────────────────────────────
os.makedirs('task3', exist_ok=True)
with open('task3/vit_val_accs.json', 'w') as f:
    json.dump({'val_accs': val_accs_vit, 'epochs': list(range(1, EPOCHS+1))}, f)

# ─── Comparison plot (requires cnn_baseline.py to have run first) ────
cnn_path = 'task3/cnn_val_accs.json'
if os.path.exists(cnn_path):
    with open(cnn_path) as f:
        cnn_data = json.load(f)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(cnn_data['epochs'], cnn_data['val_accs'],   'b-o', label='TinyCNN', markersize=4)
    ax.plot(range(1, EPOCHS+1), val_accs_vit, 'r-o', label='ViT-S',   markersize=4)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Validation Accuracy', fontsize=12)
    ax.set_title('CIFAR-10: CNN vs ViT — Validation Accuracy', fontsize=13)
    ax.legend(fontsize=11); ax.grid(alpha=0.3); ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig('task3/comparison_plot.png', dpi=150, bbox_inches='tight')
    print('Comparison plot saved to task3/comparison_plot.png')
