import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

train_data = datasets.MNIST(root="data", train=True, download=True, transform=transforms.ToTensor())


fig, ax = plt.subplots(3,3)



for i, plot in enumerate(ax.flat):
    image, label = train_data[i]
    plot.imshow(image.squeeze(), cmap="gray")
    plot.set_title(label)
    

plt.tight_layout()
plt.show()


test_data = datasets.MNIST(root="data", train=False, download=True, transform=transforms.ToTensor())
print(len(train_data))
print(len(test_data))