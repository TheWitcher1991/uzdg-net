import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from src.dataset import build_dataset
from src.model import UZDGNet


def train_model(save_path):
    X, y, _ = build_dataset()

    X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(y, dtype=torch.long)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2)

    model = UZDGNet()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(10):
        opt.zero_grad()
        out = model(Xtr)
        loss = loss_fn(out, ytr)
        loss.backward()
        opt.step()

    torch.save(model.state_dict(), save_path)
    return model
