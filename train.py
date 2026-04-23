import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ── step 1 — load data ──
print("loading data...")
with open('data.pkl', 'rb') as f:
    data = pickle.load(f)

train_data = data['trainDataset']
test_data  = data['testDataset']

# ── step 2 — convert to tensors ──
print("Converting Data...")

def convert(dataset):
    X = []
    Y = []
    for item in dataset:
        image = item['image']
        label = item['label']
        
        # flatten 28×28 grid into 784 numbers
        flat  = image.flatten()
        
        # normalize 0-255 to 0-1
        flat  = flat / 255.0
        
        X.append(flat)
        Y.append(int(label))

    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(Y, dtype=torch.long)
    return X, Y

X_train, Y_train = convert(train_data)
X_test,  Y_test  = convert(test_data)

# ── step 3 — build model ─────────────────────────────────────
class DigitModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1     = nn.Linear(784, 256)
        self.relu1   = nn.ReLU()
        self.fc2     = nn.Linear(256, 128)
        self.relu2   = nn.ReLU()
        self.fc3     = nn.Linear(128, 10)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu1(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.fc3(out)
        return out

model     = DigitModel()
loss_fn   = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ── step 4 — training loop ───────────────────────────────────
train_dataset = TensorDataset(X_train, Y_train)
test_dataset  = TensorDataset(X_test,  Y_test)

train_loader  = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=64, shuffle=False)

epochs = 10

for epoch in range(epochs):

    # ── training phase ──
    model.train()
    train_loss = 0
    correct    = 0
    total      = 0

    for X_batch, Y_batch in train_loader:
        output = model(X_batch)
        loss   = loss_fn(output, Y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        predicted   = output.argmax(dim=1)
        correct    += (predicted == Y_batch).sum().item()
        total      += Y_batch.size(0)

    train_acc  = correct / total
    train_loss = train_loss / len(train_loader)

    # ── validation phase ──
    model.eval()
    val_loss = 0
    correct  = 0
    total    = 0

    with torch.no_grad():
        for X_batch, Y_batch in test_loader:
            output    = model(X_batch)
            loss      = loss_fn(output, Y_batch)

            val_loss  += loss.item()
            predicted  = output.argmax(dim=1)
            correct   += (predicted == Y_batch).sum().item()
            total     += Y_batch.size(0)

    val_acc  = correct / total
    val_loss = val_loss / len(test_loader)

    print(f"epoch {epoch+1:2d}/{epochs}  "
          f"train loss: {train_loss:.4f}  train acc: {train_acc:.4f}  "
          f"val loss: {val_loss:.4f}  val acc: {val_acc:.4f}")

# save
torch.save(model.state_dict(), 'burmese_digit_model.pth')
print("\nmodel saved.")