import torch


def evaluate(model, loader):
    count = 0
    with torch.no_grad():
        for images, labels in loader:
            out = model(images)
            preds = torch.argmax(out, dim=1)
            count += torch.sum(preds == labels).item()
        return count / len(loader.dataset)