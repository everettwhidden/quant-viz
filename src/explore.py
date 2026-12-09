from data import get_data
import torch
from model import MLP
from torch.utils.data import DataLoader
from eval import evaluate
from torch import nn

# call to randomize starting image 
torch.manual_seed(0)

# train same image, see if model even works
def overfit_one_batch():
    images, labels = next(iter(train_loader))
    for i in range(20):
        optimizer.zero_grad()
        out = model(images)
        loss = criterion(out, labels)
        print(loss)
        loss = loss.backward()
        optimizer.step()



if __name__ == "__main__":

    train_data, test_data = get_data()
    model = MLP(784, 64, 10)
    image, label = train_data[0]
    out = model(image)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    class DataLoaderWrapper(DataLoader):
        def __init__(self, dataset, batch_size=64, shuffle=True):
            super().__init__(dataset, batch_size=batch_size, shuffle=shuffle)

    
    train_loader = DataLoaderWrapper(train_data, batch_size=64, shuffle=True)


    images, labels = next(iter(train_loader))
    print(images.shape)
    print(labels.shape)

    accuracy = evaluate(model, train_loader)
    print(accuracy)

