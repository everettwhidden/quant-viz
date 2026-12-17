import copy
import math

import torch
from torch import nn

from .eval import evaluate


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
