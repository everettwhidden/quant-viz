from torchvision import datasets, transforms

def get_data():
    train_data = datasets.MNIST(root="data", train=True, download=True, transform=transforms.ToTensor())
    test_data = datasets.MNIST(root="data", train=False, download=True, transform=transforms.ToTensor())
    return train_data, test_data