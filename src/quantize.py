from data import get_data
import torch
from model import MLP
from torch.utils.data import DataLoader
from eval import evaluate
import copy
from torch import nn
import math

model = MLP(784, 64, 10)
weights = torch.load("results/mlp.pt")
model.load_state_dict(weights)

train_data, test_data = get_data()
test_loader = DataLoader(test_data, batch_size=64)

def model_size_bytes(m, bits):
    total = 0
    for layer in m.modules():
        if isinstance(layer, nn.Linear):
            total += layer_size_bytes(layer, bits)
    return total

def layer_size_bytes(layer, bits):
    weights = math.ceil((layer.weight.numel() * bits)/8)
    if layer.bias is not None:
        biases = (layer.bias.numel())
    else:
        biases = 0
    floats = (biases + 1) * 4
    return weights + floats
    
def quantize(w, b):
    max_abs = w.abs().max().item()
    s = max_abs / (2**(b-1) - 1)
    q = torch.round(w/s).to(torch.int8)
    return q, s

def quantize_model(model, b, layer_name=None):
    m = copy.deepcopy(model)
    for name, layer in m.named_modules():
        if isinstance(layer, nn.Linear) and (layer_name is None or name == layer_name):
            q, s = quantize(layer.weight, b)
            with torch.no_grad():    
                layer.weight.copy_(s * q.float())
    return m

def layer_sensitivity(model, loader, bits_list):
    m = copy.deepcopy(model)
    acc_table = {}
    for name, layer in m.named_modules():
        if not isinstance(layer, nn.Linear):
            continue
        acc_table[name] = {}
        for b in bits_list:
            q_model = quantize_model(m, b, name)
            accuracy = evaluate(q_model, loader)
            bytes = layer_size_bytes(layer, b)
            acc_table[name][b] = accuracy, bytes
    return acc_table


if __name__ == "__main__":
    m = copy.deepcopy(model)

 
    print("all 8-bit:", evaluate(quantize_model(model, 8), test_loader))         # 96.52
    print("all 3-bit:", evaluate(quantize_model(model, 3), test_loader))         # 91.48


    print("fc1 3-bit:", evaluate(quantize_model(model, 3, layer_name="fc1"), test_loader))  # 95.55
    print("fc2 3-bit:", evaluate(quantize_model(model, 3, layer_name="fc2"), test_loader))  # ?

    print("original:", evaluate(model, test_loader)) 


    print("accuracy prints")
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
    print(layer_sensitivity(model, test_loader, [8,6,4,3,2]))









    