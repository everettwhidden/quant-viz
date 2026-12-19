import torch.nn as nn
import math 
def layer_macs(layer):
    if isinstance(layer, nn.Linear):
        return layer.in_features * layer.out_features

def layer_bytes_moved(layer, bits):
    if isinstance(layer, nn.Linear):
        return math.ceil(layer.in_features * layer.out_features) * bits/8 + 4*(layer.in_features + 2*layer.out_features + 1)