from data import get_data
import torch
from model import MLP
from torch.utils.data import DataLoader
from eval import evaluate
import copy

model = MLP(784, 64, 10)
weights = torch.load("results/mlp.pt")
model.load_state_dict(weights)

train_data, test_data = get_data()
test_loader = DataLoader(test_data, batch_size=64)

def quantize(w, b):
    max_abs = w.abs().max().item()
    s = max_abs / (2**(b-1) - 1)
    q = torch.round(w/s)
    w_hat = s*q
    return w_hat

if __name__ == "__main__":
    
    for b in [8, 6, 4, 3, 2]:
        m = copy.deepcopy(model)
        with torch.no_grad(): 
            m.fc1.weight.copy_(quantize(m.fc1.weight, b))
            m.fc2.weight.copy_(quantize(m.fc2.weight, b))
        accruacy = evaluate(m, test_loader)
        print(accruacy)
