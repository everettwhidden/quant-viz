import matplotlib.pyplot as plt

from .quantize import quantize_model, model_size_bytes, layer_sensitivity
from .eval import evaluate

class AnalysisResult():
    def __init__(self, baseline, sweep, layers):
        self.baseline = baseline
        self.sweep = sweep
        self.layers = layers


def analyze(model, loader, bits):
    baseline = evaluate(model, loader)
    sweep = {}
    for bit in bits:
        q_model = quantize_model(model, bit)
        sweep[bit] = evaluate(q_model, loader), model_size_bytes(q_model, bit)
    layers = layer_sensitivity(model, loader, bits)
    return AnalysisResult(baseline, sweep, layers)
    
        


