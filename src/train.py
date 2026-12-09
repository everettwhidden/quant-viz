import torch
from torch import nn
from torch.utils.data import DataLoader

from data import get_data
from model import MLP
from eval import evaluate

torch.manual_seed(0)

if __name__ == "__main__":
    
    train_data, test_data = get_data()
    model = MLP(784, 64, 10)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=64)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


    
    images, labels = next(iter(train_loader))
    for i in range(20):
        optimizer.zero_grad()
        out = model(images)
        loss = criterion(out, labels)
        print(loss)
        loss = loss.backward()
        optimizer.step()
