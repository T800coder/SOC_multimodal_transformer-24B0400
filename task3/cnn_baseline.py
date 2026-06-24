"""
Task 3 — Part B: Tiny CNN Baseline on CIFAR-10
Reference model to compare against ViT. Target: 65–70% validation accuracy.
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
BATCH_SIZE = 64
EPOCHS     = 10
LR         = 1e-3
SEED       = 42

torch.manual_seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {device}')

# ─── Data: CIFAR-10 ─────────────────────────────────────────────────
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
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

CLASSES = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')

# ─── Manual shape exercise (printed before model) ───────────────────
print("\n=== Manual Conv2d Shape Exercise ===")
print("Input:  (B, 3, 32, 32)")
print("Conv2d(3->32, kernel=3, pad=1, stride=1)")
print("  H_out = (32 + 2*1 - 3) / 1 + 1 = 32")
print("  Output: (B, 32, 32, 32)")
print("MaxPool2d(2,2): (B, 32, 16, 16)")
print("After conv2 + pool: (B, 64, 8, 8)")
print("After conv3 + pool: (B, 128, 4, 4)")
print("Flatten: (B, 128*4*4) = (B, 2048)")
print("=" * 40)

# ─── Model ──────────────────────────────────────────────────────────
class TinyCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1   = nn.Conv2d(3,   32,  kernel_size=3, padding=1)
        self.conv2   = nn.Conv2d(32,  64,  kernel_size=3, padding=1)
        self.conv3   = nn.Conv2d(64,  128, kernel_size=3, padding=1)
        self.pool    = nn.MaxPool2d(2, 2)
        self.bn1     = nn.BatchNorm2d(32)
        self.bn2     = nn.BatchNorm2d(64)
        self.bn3     = nn.BatchNorm2d(128)
        self.fc1     = nn.Linear(128 * 4 * 4, 256)
        self.fc2     = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # (B,32,16,16)
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # (B,64, 8, 8)
        x = self.pool(F.relu(self.bn3(self.conv3(x))))   # (B,128,4, 4)
        x = x.flatten(1)                                  # (B,2048)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)

model = TinyCNN().to(device)
print(f'TinyCNN parameters: {sum(p.numel() for p in model.parameters()):,}')

# ─── Training ────────────────────────────────────────────────────────
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

train_accs, val_accs, train_losses = [], [], []

for epoch in range(EPOCHS):
    # ── Train ──
    model.train()
    correct, total, running_loss = 0, 0, 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss   = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * y.size(0)
        correct      += (logits.argmax(1) == y).sum().item()
        total        += y.size(0)
    train_acc  = correct / total
    train_loss = running_loss / total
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

    train_accs.append(train_acc)
    val_accs.append(val_acc)
    train_losses.append(train_loss)
    print(f'Epoch {epoch+1:2d}/{EPOCHS} | '
          f'train_acc={train_acc:.4f} | val_acc={val_acc:.4f} | loss={train_loss:.4f}')

print(f'\nBest val accuracy: {max(val_accs):.4f} at epoch {val_accs.index(max(val_accs))+1}')

# ─── Plot ────────────────────────────────────────────────────────────
os.makedirs('task3', exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
epochs_x = range(1, EPOCHS+1)

axes[0].plot(epochs_x, train_accs, 'b-o', label='Train', markersize=4)
axes[0].plot(epochs_x, val_accs,   'r-o', label='Val',   markersize=4)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
axes[0].set_title('TinyCNN Accuracy on CIFAR-10')
axes[0].legend(); axes[0].grid(alpha=0.3)
axes[0].set_ylim(0, 1)

axes[1].plot(epochs_x, train_losses, 'g-o', markersize=4)
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Cross-Entropy Loss')
axes[1].set_title('TinyCNN Training Loss'); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('task3/cnn_curves.png', dpi=150, bbox_inches='tight')
print('Curves saved to task3/cnn_curves.png')

# Export val_accs for comparison plot
import json
with open('task3/cnn_val_accs.json', 'w') as f:
    json.dump({'val_accs': val_accs, 'epochs': list(epochs_x)}, f)
