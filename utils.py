import torch
from torch.utils.data import random_split
import numpy as np

import os
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

import notify2


def save_network(model, epoch, dir_path=''):
    save_filename = f'model_at_epoch_{epoch}.pth' 
    # save_path = os.path.join(f'./loo_as_loss/savedModels/{folder_name}/', save_filename)
    save_path = os.path.join(f'{dir_path}/', save_filename)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    

def clamp(eps, input):
    input[input >= 0] = torch.clamp(input[input >= 0], eps, (1 - eps))
    input[input < 0] = torch.clamp(input[input < 0], -(1 - eps), -eps)
    return input.cpu()

def write_to_csv(dir_path, file_name, data):
    os.makedirs(dir_path, exist_ok=True)
    df = pd.DataFrame(data)    
    df.to_csv(f"{dir_path}/{file_name}", index=False, header=False)

def show_notification(title, message):
    """Displays a desktop notification."""
    notify2.init("Notification")
    notification = notify2.Notification(title, message)
    notification.show()

def get_group_frequencies(train_group_labels):    
    group_labels, group_counts_arr = np.unique(train_group_labels, return_counts=True)
    group_counts = dict(zip(group_labels, group_counts_arr))
    print(f"\n\nGroup Counts: {group_counts}\n\n\n")
    sample_weights = torch.zeros(len(train_group_labels), dtype=torch.float32)
    for group_label, group_count in group_counts.items():
        print(f"Group {group_label} has {group_count} samples.")
        mask = (train_group_labels == group_label)
        sample_weights[mask] = 1.0 / group_count
    # print(f"\n\n\nGroup based sample weights (first 10): {sample_weights[::20]}\n")
    return group_counts, sample_weights
       
# def evaluate_metrics(loader, model):
#     errors_by_group = torch.zeros(4)
#     group_totals = torch.zeros(4)
#     all_y = []
#     all_y_hat_probs = []

#     model.eval()
#     with torch.no_grad():
#         for X, y, metadata in loader:
#             X, y, metadata = X.cuda(), y.cuda(), metadata.cuda()

#             group = metadata[:, 0] * 2 + metadata[:, 1]

#             logits = model(X).cpu()  # shape: [N, 2]
#             preds = logits.argmax(dim=1)  # shape: [N]
#             probs = torch.softmax(logits, dim=1)[:, 1]  # P(class 1)

#             mismatches = preds != y.cpu()
#             for g in group[mismatches]:
#                 # print(group)
#                 errors_by_group[int(g.item())] += 1
#             for g in group:
#                 group_totals[int(g.item())] += 1

#             all_y.append(y.cpu())
#             all_y_hat_probs.append(probs.cpu())

#     all_y = torch.cat(all_y).squeeze().numpy()
#     all_y_hat_probs = torch.cat(all_y_hat_probs).numpy()

#     group_accs = (group_totals - errors_by_group) / group_totals
#     auc = float(roc_auc_score(all_y, all_y_hat_probs))
#     avg_acc = float(((all_y_hat_probs > 0.5) == all_y).mean())
#     wacc = group_accs.min().item()

#     return auc, avg_acc, wacc

def evaluate_metrics(loader, model):
    # --- FIX: Initialize these variables first! ---
    # We use .cuda() so we can do math without moving data back and forth
    group_totals = torch.zeros(4, device='cuda')
    correct_by_group = torch.zeros(4, device='cuda')
    # ----------------------------------------------

    all_y = []
    all_y_hat_probs = []

    model.eval()
    with torch.no_grad():
        for X, y, metadata in loader:
            X, y, metadata = X.cuda(), y.cuda(), metadata.cuda()

            group = metadata[:, 0] * 2 + metadata[:, 1]

            logits = model(X)
            preds = logits.argmax(dim=1)
            probs = torch.softmax(logits, dim=1)[:, 1]

            correct_mask = (preds == y)
            
            # --- FIX: Use the initialized variables ---
            group_totals += torch.bincount(group, minlength=4)
            correct_by_group += torch.bincount(group[correct_mask], minlength=4)
            # ------------------------------------------

            all_y.append(y.cpu())
            all_y_hat_probs.append(probs.cpu())

    all_y = torch.cat(all_y).squeeze().numpy()
    all_y_hat_probs = torch.cat(all_y_hat_probs).numpy()

    # Move to CPU only at the very end for the final division
    group_totals = group_totals.cpu()
    correct_by_group = correct_by_group.cpu()

    # Avoid division by zero
    group_accs = torch.zeros_like(group_totals)
    mask = group_totals > 0
    group_accs[mask] = correct_by_group[mask] / group_totals[mask]
    
    auc = float(roc_auc_score(all_y, all_y_hat_probs))
    avg_acc = float(((all_y_hat_probs > 0.5) == all_y).mean())
    wacc = group_accs.min().item()

    return auc, avg_acc, wacc, group_accs

def get_loader_targets(loader):
    all_labels = []

    for _, labels in loader:  # Assuming wb is an instance of WBDataset
        all_labels.append(labels)

    all_labels = torch.cat(all_labels)
    return all_labels

def save_best_wacc(best_wacc, dir_name="./investigate_loo_waterbirds/savedModels", folder_name=''):
    # Save the best_wacc to a file
    wacc_filename = 'best_wacc.txt'
    wacc_path = os.path.join(f'{dir_name}/{folder_name}/', wacc_filename)
    os.makedirs(os.path.dirname(wacc_path), exist_ok=True)
    with open(wacc_path, 'w') as f:
        f.write(f'{best_wacc}\n')  # Store the best_wacc value

def get_error_set(model, dataset_train):
    train_loader = torch.utils.data.DataLoader(dataset_train, batch_size=128, shuffle=False)
    all_errors = []
    with torch.no_grad():
        for X, y, _ in train_loader:
            y_hat = (model(X.cuda()).squeeze() > 0).cpu()
            all_errors.append(y_hat != y)
    return torch.cat(all_errors)


def plot_across_lambdas(model_metric_1, model_metric_2, train_lam, model_name_1="LOO", model_name_2="ERM", metric_name="AUC", save_dir="analysis/plots/test_time_eval"):
    # train_lam = 0.05 
    test_lam = torch.linspace(0, 1, 21)

    plt.figure(figsize=(8, 3))
    plt.plot(test_lam.numpy(), model_metric_1, '.-', label=f"{model_name_1} {metric_name}")
    plt.plot(test_lam.numpy(), model_metric_2, '.-', label=f"{model_name_2} {metric_name}")
    yl = plt.ylim()
    plt.plot(train_lam*np.ones(2), yl, 'k--')
    plt.ylim(yl)
    plt.title(f"{metric_name} for LOO vs ERM")
    plt.xlabel('$\\lambda$')
    plt.ylabel(f'{metric_name}')
    plt.legend()
    os.makedirs(f"{save_dir}/{train_lam}/", exist_ok=True)
    plt.savefig(f"{save_dir}/{train_lam}/{metric_name}_between_{model_name_1}_and_{model_name_2}.png")
    plt.show()
    plt.close()