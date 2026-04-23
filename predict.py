import pickle
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Burmese digit characters for display
burmese = ['၀','၁','၂','၃','၄','၅','၆','၇','၈','၉']

# load test data
with open('data.pkl', 'rb') as f:
    data = pickle.load(f)
test_data = data['testDataset']

# model definition — same as training
class DigitModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1   = nn.Linear(784, 256)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.fc3   = nn.Linear(128, 10)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu1(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.fc3(out)
        return out

# load saved model
model = DigitModel()
model.load_state_dict(torch.load('burmese_digit_model.pth'))
model.eval()

# predict on 10 random test images
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
axes = axes.flatten()

import random
indices = random.sample(range(len(test_data)), 10)

for i, idx in enumerate(indices):
    item   = test_data[idx]
    image  = item['image']
    label  = int(item['label'])

    # preprocess — same as training
    flat   = image.flatten() / 255.0
    tensor = torch.tensor(flat, dtype=torch.float32).unsqueeze(0)

    # predict
    with torch.no_grad():
        output    = model(tensor)
        predicted = output.argmax(dim=1).item()
        probs     = torch.softmax(output, dim=1)[0]
        confidence = probs[predicted].item()

    # display
    axes[i].imshow(image, cmap='gray')
    color = 'green' if predicted == label else 'red'
    axes[i].set_title(
        f"true: {label}\n"
        f"pred: {predicted} {confidence:.0%}",
        color=color
    )
    axes[i].axis('off')

plt.tight_layout()
plt.savefig('predictions.png')
print("saved predictions.png")