from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from data import get_data


train_data, test_data = get_data()
fig, ax = plt.subplots(3,3)



for i, plot in enumerate(ax.flat):
    image, label = train_data[i]
    plot.imshow(image.squeeze(), cmap="gray")
    plot.set_title(label)
    

plt.tight_layout()
plt.show()


