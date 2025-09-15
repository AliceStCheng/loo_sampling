import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from loo_estimate import get_prediction_vars, get_estimated_nll
from evaluate_epoch import evaluate_train

def run_epoch(model, opt, train_loader, trainloader_eval, trainloader_vars, weight_decay, train_targets, normalised_rwg_weights):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    eps = 1e-9 
    kl_divs = []
    # for X, y, _ in train_loader:
    for batch_idx, (X, y, _) in enumerate(train_loader):
        X, y = X.cuda(), y.cuda()
        opt.zero_grad()
        if batch_idx % 10 == 0:
            residuals, logits = evaluate_train(model, opt, trainloader_eval)  # these are torch tensors
            vars = get_prediction_vars(model, trainloader_vars, weight_decay)
            loo_score = get_estimated_nll(residuals, torch.tensor(vars), logits, train_targets)
            normalized_loo = loo_score/sum(loo_score)
            kl_divergence = F.kl_div((normalized_loo + eps).log(), normalised_rwg_weights, reduction='sum')
            print(kl_divergence)
            kl_divs.append(kl_divergence)

        y_hat = model(X)  # shape: [batch_size, 2]
        loss = loss_fn(y_hat, y.long())
        loss.backward()
        opt.step()

        total_loss += loss.item()
        preds = y_hat.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return total_loss, correct / total, kl_divs, loo_score
