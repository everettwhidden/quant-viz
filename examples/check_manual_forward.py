import copy

import torch
from torch.utils.data import DataLoader

from data import get_data
from model import MLP
from quantscope.quantize import quantize
from quantscope.manual_forward import my_forward, my_forward_int

model = MLP(784, 64, 10)
weights = torch.load("results/mlp.pt")
model.load_state_dict(weights)

train_data, test_data = get_data()

test_loader = DataLoader(test_data, batch_size=64)

x, labels = next(iter(test_loader))


if __name__ == "__main__":
    torch.no_grad()
    old = model(x)
    
    out = my_forward(x, model.fc1.weight, model.fc1.bias,
                    model.fc2.weight, model.fc2.bias)
    
    print(torch.allclose(old,out))
    print((old - out).abs().max())

    m = copy.deepcopy(model)
    print("Int test")
    with torch.no_grad():
        q1, s1 = quantize(m.fc1.weight, 8)
        q2, s2 = quantize(m.fc2.weight, 8)
        b1 = m.fc1.bias
        b2 = m.fc2.bias
        int_out = my_forward_int(x, q1, s1, b1, q2, s2, b2)
        print(int_out)

        out = my_forward(x, s1 * q1.float(), b1, s2 * q2.float(), b2)
        print(out)

        print(torch.allclose(int_out, out, atol=1e-4))
        print((int_out - out).abs().max())
