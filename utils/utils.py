import torch
from torch.utils.data import random_split
import numpy as np

import os
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from models.models import ConvNet
from datasets.color_mnist import ColorMNIST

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
    return input.cpu().numpy()

def write_to_csv(dir_path, file_name, data):
    os.makedirs(dir_path, exist_ok=True)
    df = pd.DataFrame(data)    
    df.to_csv(f"{dir_path}/{file_name}", index=False)

def show_notification(title, message):
    """Displays a desktop notification."""
    notify2.init("Notification")
    notification = notify2.Notification(title, message)
    notification.show()

def get_group_frequencies(dataset):
    group_counts = defaultdict(int)
    
    # Iterate over the dataset and update the group counts
    for _, _, group in dataset:
        group_counts[group] += 1
    
    return dict(group_counts)

def evaluate_metrics(loader, model):
    errors_by_group = torch.zeros(4)
    group_totals = torch.zeros(4)
    for X, y, group in loader:
        with torch.no_grad():
            y_hat = model(X.cuda())
        for g in group[((y_hat > 0).float() != y)]:
            errors_by_group[int(g)] += 1
        for g in group:
            group_totals[int(g)] += 1       

    group_accs = (group_totals - errors_by_group) / group_totals
    auc = float(roc_auc_score(y.numpy(), y_hat.numpy()))
    avg_acc = float(((y_hat.numpy() > 0) == y.numpy()).mean())
    wacc = group_accs.min()

    return auc, avg_acc, wacc#, group_accs.to_list()

def save_best_wacc(best_wacc, dir_name="./jtt_across_shifts/savedModels", folder_name=''):
    # Save the best_wacc to a file
    wacc_filename = 'best_wacc.txt'
    wacc_path = os.path.join(f'{dir_name}/{folder_name}/', wacc_filename)
    os.makedirs(os.path.dirname(wacc_path), exist_ok=True)
    with open(wacc_path, 'w') as f:
        f.write(f'{best_wacc}\n')  # Store the best_wacc value

def get_error_set(model, dataset_train):
    train_loader = torch.utils.data.DataLoader(dataset_train, batch_size=64, shuffle=False)
    all_errors = []
    with torch.no_grad():
        for X, y, _ in train_loader:
            y_hat = (model(X.cuda()).squeeze() > 0).cpu()
            all_errors.append(y_hat != y)
    return torch.cat(all_errors)

def get_train_val_data(lam):
    # Fixed so that training size is 20x validation size. 
    # Val is not used in evaluate across lambdas - only used for wacc, hence same distribution as train
    dataset = ColorMNIST('data', lam=lam, train=True, download=False)
    val_size = int(len(dataset)/21)
    train_size = len(dataset) - val_size
    dataset_train, dataset_val = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    return dataset_train, dataset_val

def load_model(model_file):
    model = ConvNet()
    # model_file = "./savedModels/early_stopping_erm_covnet/model_at_epoch_59.pth"
    model.cuda()
    checkpoint = torch.load(model_file, weights_only=False)
    model.load_state_dict(checkpoint)
    return model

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