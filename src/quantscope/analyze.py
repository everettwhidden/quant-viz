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

    def plot_accuracy(self, path="results/accuracy_vs_bits.png"):
        bits = sorted(self.sweep.keys(), reverse=True)
        full_acc = [self.sweep[b][0] * 100 for b in bits]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        for ax in (ax1, ax2):    
            ax.plot(bits, full_acc, marker="o", label="full model")
            for name, results in self.layers.items():
                y_list = [results[b][0] * 100 for b in bits]
                ax.plot(bits, y_list, marker="o", label=f"{name} only") 
            ax.axhline(self.baseline * 100, linestyle="--", label="float32")
            ax.set_xlabel("bits")
            ax.set_ylabel("accuracy (%)")
            ax.invert_xaxis()

        ax2.set_ylim(90, 100)
        ax1.set_title("full range")
        ax2.set_title("zoomed")
        ax1.legend()
        ax2.legend()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)

    def plot_size(self, path="results/size.png"):
        bits = sorted(self.sweep.keys(), reverse=True)
        sizes_kb = [self.sweep[b][1]/1000 for b in bits]

        fig, ax = plt.subplots(figsize = (6, 4))
        ax.plot(bits, sizes_kb, marker="o", label="full_model")
        ax.axhline(self.baseline_bytes/1000, linestyle="--", label="float32")
        ax.set_xlabel("bits")
        ax.set_ylabel("size (KB)")
        ax.set_title("bits vs bytes")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)



        

def analyze(model, loader, bits):
    baseline = evaluate(model, loader)
    sweep = {} # entire model gets quantized
    for bit in bits:
        q_model = quantize_model(model, bit)
        sweep[bit] = evaluate(q_model, loader), model_size_bytes(q_model, bit)          # acc, bytes
    layers = layer_sensitivity(model, loader, bits)
    baseline_bytes = sum(p.numel() for p in model.parameters()) * 4
    return AnalysisResult(baseline, sweep, layers, baseline_bytes)

    
        


