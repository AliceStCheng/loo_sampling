import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from loo_estimate import get_prediction_vars, get_estimated_nll
from evaluate_epoch import evaluate_train
# from utils import write_to_csv

def run_epoch(model, opt, train_loader, trainloader_eval, trainloader_vars, weight_decay, train_targets, normalised_rwg_weights, run):
    model.train()
    loss_fn_pointwise = nn.CrossEntropyLoss(reduction='none')
    total_loss = 0.0
    correct = 0
    total = 0

    eps = 1e-9 
    loo_stats = {}
    # for X, y, _ in train_loader:
    for batch_idx, (X, y, _) in enumerate(train_loader):
        opt.zero_grad()
        X, y = X.cuda(), y.cuda()
        y_hat = model(X)  # shape: [batch_size, 2]
        
        pointwise_loss = loss_fn_pointwise(y_hat, y.long())
        scalar_loss = pointwise_loss.mean()

        if batch_idx % 10 == 0:
            model.eval()
            with torch.no_grad():
                residuals, logits = evaluate_train(model, opt, trainloader_eval)  # these are torch tensors
                vars = get_prediction_vars(model, trainloader_vars, weight_decay)
                loo_score = get_estimated_nll(residuals, torch.tensor(vars), logits, train_targets)

                normalized_loo = loo_score/sum(loo_score)
                kl_divergence = F.kl_div((normalized_loo + eps).log(), normalised_rwg_weights, reduction='sum')
                reverse_kl_divergence = F.kl_div(normalised_rwg_weights, (normalized_loo + eps).log(), reduction='sum')
                print(kl_divergence)

                loo_stats[batch_idx] = { # gives number of batches
                    'loo_score': loo_score.detach().cpu().tolist(),
                    'kl_divergence': kl_divergence.item(),
                    'reverse_kl_divergence': reverse_kl_divergence.item(),
                    'pointwise_loss': pointwise_loss.detach().cpu().tolist()
                }
            # write_to_csv(f'results/loo_score', f'erm_loo_score_{run+1}_batch_{batch_idx*4}.csv', loo_score) # you have accidentally saved this as erm_train_losses before. 
            # write_to_csv(f'results/kl_divs', f'erm_kl_divs_{run+1}_batch_{batch_idx*4}.csv', loo_score)
            model.train()

        scalar_loss.backward()
        opt.step()
        total_loss += scalar_loss.item()
        preds = y_hat.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return total_loss, correct / total, loo_stats
