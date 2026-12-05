import torch

with torch.no_grad():
    def evaluate(model, loader):
        count = 0
        for images, labels in loader:
            out = model(images)
            preds = torch.argmax(out, dim=1)
            count += torch.sum(preds == labels).item()
        return count / len(loader.dataset)