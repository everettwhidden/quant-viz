import torch
from torch.utils.data import DataLoader

from model import MLP
from data import get_data

model = MLP(784, 64, 10)
weights = torch.load("results/mlp.pt")
model.load_state_dict(weights)

train_data, test_data = get_data()


def my_forward(x, W1, b1, W2, b2 ):
    x = x.flatten(1)
    #print(x.shape)
    h = x @ W1.T + b1
    #print(h.shape)
    h = h * (h > 0)
    logits = h @ W2.T + b2
    #print(logits.shape)
    return logits


test_loader = DataLoader(test_data, batch_size=64)

x, labels = next(iter(test_loader))


if __name__ == "__main__":
    torch.no_grad()
    old = model(x)
    out = my_forward(x, model.fc1.weight, model.fc1.bias,
                    model.fc2.weight, model.fc2.bias)
    
    print(torch.allclose(old,out))
    print((old - out).abs().max())
    