import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('data.pkl', 'rb') as f:
    data = pickle.load(f)

train = data['trainDataset']

# look at first 10 examples
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
axes = axes.flatten()

for i in range(10):
    item  = train[i]
    image = item['image']
    label = item['label']
    axes[i].imshow(image, cmap='gray')
    axes[i].set_title(f"label: {label}")
    axes[i].axis('off')

plt.tight_layout()
plt.savefig('sample_digits.png')
print("saved sample_digits.png")
print("\nfirst 10 labels:")
for i in range(10):
    print(f"  item {i} → label {train[i]['label']}")