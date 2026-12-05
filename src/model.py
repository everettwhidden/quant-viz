import torch
from data import get_data

train_data, test_data = get_data()


torch.manual_seed(0)

class MLP(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.flatten = torch.nn.Flatten()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.relu = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


if __name__ == "__main__":
    image, label = train_data[0]

    model = MLP(784, 64, 10)
    out = model(image)

    print(out)
    print(out.shape)
    print(label)

    print(torch.argmax(out, dim = 1))