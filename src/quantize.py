from data import get_data
import torch
from model import MLP
from torch.utils.data import DataLoader
from eval import evaluate
from torch import nn

model = MLP(784, 64, 10)
weights = torch.load("results/mlp.pt")
model.load_state_dict(weights)

def quantize(w, b):
    max_abs = w.abs().max().item()
    s = max_abs / (2**(b-1) - 1)
    q = torch.round(w/s)
    w_hat = s*q
    return w_hat

w = torch.tensor([0.9, 0.4, 0.05, -0.6])
print(quantize(w, 2))
print(quantize(w, 3))
