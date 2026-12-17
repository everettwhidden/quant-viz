import copy

import torch
from torch.utils.data import DataLoader

from data import get_data
from model import MLP
from quantscope.eval import evaluate
from quantscope.quantize import quantize, quantize_model, layer_sensitivity

model = MLP(784, 64, 10)
weights = torch.load("results/mlp.pt")
model.load_state_dict(weights)

train_data, test_data = get_data()
test_loader = DataLoader(test_data, batch_size=64)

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
