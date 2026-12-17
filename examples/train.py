import torch
from torch import nn
from torch.utils.data import DataLoader

from data import get_data
from model import MLP
from quantscope.eval import evaluate

torch.manual_seed(0)

if __name__ == "__main__":
    
    train_data, test_data = get_data()
    model = MLP(784, 64, 10)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=64)

    # input is the output of model(images) - the forward running on the batch
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


    for epoch in range(5):
        model.train()
        
        for i, (images, labels) in enumerate(train_loader):
        
            optimizer.zero_grad()
            out = model(images)
            loss = criterion(out, labels)
            if i % 100 == 0:
                print(i)
                print(loss)
            loss.backward()
            optimizer.step()

        model.eval()

        accuracy = evaluate(model, test_loader)

        print(f"Accruacy: {accuracy*100}%")
        print(f"Epoch {epoch + 1}")
        
    
    torch.save(model.state_dict(), "results/mlp.pt")