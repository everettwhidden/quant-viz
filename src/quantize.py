from data import get_data
import torch
from model import MLP
from torch.utils.data import DataLoader
from eval import evaluate
import copy
from torch import nn

model = MLP(784, 64, 10)
weights = torch.load("results/mlp.pt")
model.load_state_dict(weights)

train_data, test_data = get_data()
test_loader = DataLoader(test_data, batch_size=64)

def model_size_bytes(m, bits):
    weights = ((m.fc1.weight.numel() + m.fc2.weight.numel()) * bits)/8
    biases = (m.fc1.bias.numel() + m.fc2.bias.numel()) * 4
    scales = 2 * 4
    return weights + biases + scales

def quantize(w, b):
    max_abs = w.abs().max().item()
    s = max_abs / (2**(b-1) - 1)
    q = torch.round(w/s).to(torch.int8)
    return q, s

def quantize_model(model, b):
    m = copy.deepcopy(model)
    for layer in m.modules():
        if isinstance(layer, nn.Linear):
            q, s = quantize(layer.weight, b)
            with torch.no_grad():    
                layer.weight.copy_(s * q.float())
    return m

    

if __name__ == "__main__":
    m = copy.deepcopy(model)
    for b in [8, 6, 4, 3, 2]:
        
        with torch.no_grad(): 
            q1, s1 = quantize(m.fc1.weight, b)
            m = quantize_model(model, b)
            q2, s2 = quantize(m.fc2.weight, b)
            m = quantize_model(model, b)
        accuracy = evaluate(m, test_loader)
        print(accuracy)
        accuracy_og = evaluate(model, test_loader)
    print(accuracy_og)








    