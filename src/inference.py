import torch

from src.model import UZDGNet

LABELS = ["Грубый корм", "Комбикорм", "Жидкость"]


def load_model(path):
    model = UZDGNet()
    model.load_state_dict(torch.load(path))
    model.eval()
    return model


def predict(model, signal):
    x = torch.tensor(signal, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
    idx = probs.argmax().item()
    return LABELS[idx], probs[0][idx].item()
