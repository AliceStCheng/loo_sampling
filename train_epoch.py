import torch
import torch.nn as nn
import numpy as np


def run_epoch(model, opt, train_loader):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for X, y, _ in train_loader:
        X, y = X.cuda(), y.cuda()
        opt.zero_grad()

        y_hat = model(X)  # shape: [batch_size, 2]
        loss = loss_fn(y_hat, y.long())
        loss.backward()
        opt.step()

        total_loss += loss.item()
        preds = y_hat.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return total_loss, correct / total
