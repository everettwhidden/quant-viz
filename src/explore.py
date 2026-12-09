from data import get_data
import torch
from model import MLP
from torch.utils.data import DataLoader
from eval import evaluate

torch.manual_seed(0)


if __name__ == "__main__":

    train_data, test_data = get_data()
    model = MLP(784, 64, 10)
    image, label = train_data[0]
    out = model(image)


    class DataLoaderWrapper(DataLoader):
        def __init__(self, dataset, batch_size=64, shuffle=True):
            super().__init__(dataset, batch_size=batch_size, shuffle=shuffle)

    
    loader = DataLoaderWrapper(test_data, batch_size=64, shuffle=True)
    

    images, labels = next(iter(loader))
    print(images.shape)
    print(labels.shape)

    accuracy = evaluate(model, loader)
    print(accuracy)
