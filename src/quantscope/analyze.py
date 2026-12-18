import matplotlib.pyplot as plt

from .quantize import quantize_model, model_size_bytes, layer_sensitivity
from .eval import evaluate

class AnalysisResult():
    def __init__(self, baseline, sweep, layers, baseline_bytes):
        self.baseline = baseline
        self.sweep = sweep
        self.layers = layers
        self.baseline_bytes = baseline_bytes

    def summary(self):
        bits_list = sorted(self.sweep.keys(), reverse=True)

        print("quantscope analysis")
        base = f"baseline (float32): {self.baseline*100:.2f}%"
        base += f"   {self.baseline_bytes:,} B"
        print(base)
        print()

        # full model at each bit width
        print("full model")
        print(f"{'bits':>4} {'accuracy':>10} {'size':>10} {'smaller':>8}")
        for b in bits_list:
            acc, size = self.sweep[b]
            line = f"{b:>4} {acc*100:>9.2f}% {size:>8,} B"
            if hasattr(self, "baseline_bytes"):
                line += f" {self.baseline_bytes / size:>7.1f}x"
            print(line)
        print()

        # one layer quantized at a time
        print("per layer (only that layer quantized)")
        header = f"{'layer':<8}" + "".join(f"{b:>9}" for b in bits_list)
        print(header)
        for name, results in self.layers.items():
            row = f"{name:<8}"
            for b in bits_list:
                acc, _ = results[b]
                row += f"{acc*100:>8.2f}%"
            print(row)
        

def analyze(model, loader, bits):
    baseline = evaluate(model, loader)
    sweep = {}
    for bit in bits:
        q_model = quantize_model(model, bit)
        sweep[bit] = evaluate(q_model, loader), model_size_bytes(q_model, bit)
    layers = layer_sensitivity(model, loader, bits)
    baseline_bytes = sum(p.numel() for p in model.parameters()) * 4
    return AnalysisResult(baseline, sweep, layers, baseline_bytes)

    
        


