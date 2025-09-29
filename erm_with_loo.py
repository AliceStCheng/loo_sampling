import argparse
import numpy as np
import torch
import os
import matplotlib.pyplot as plt

import torch.nn as nn
from torchvision import models
from train_epoch import run_epoch
from evaluate_epoch import evaluate_train
from loo_estimate import get_prediction_vars, get_estimated_nll
from utils import save_network, write_to_csv, show_notification, evaluate_metrics, get_loader_targets
from tqdm import tqdm
from waterbirds import WBDataset
from plotting import plot_boxplot
from utils import get_group_frequencies
# from utils import get_group_frequencies
# from plotting import plot_boxplot, plot_group_means, plot_weight_distribution


"""
The goal here is to investigate how groups relate to the MPE's LOO score. Using RWG's hyperparameters, we used LOO score instead of RWG to reweight the instances.

This used hyperparameters from JTT for the init model, then RWG hyperparameters for the training model, based on BalancingGroups's reported figures. 
The key difference here is that the batch size for every dataloader is kept at 128.

"""

parser = argparse.ArgumentParser(description="Run ERM, with LOO Upsampling")
parser.add_argument("--save_dir_name", type=str, default='test') 
parser.add_argument("--init_epochs", type=int, default=1, help="Number of epochs for gaining LOO weights")
parser.add_argument("--epochs", type=int, default=300, help="Number of epochs")
args = parser.parse_args()

print("\nRun ERM, with LOO Upsampling\n")

init_epochs = args.init_epochs
N_runs = 5
seeds_used = []
for run in range(N_runs):

    results_dir = f'results/loo_weighted_erm_5_runs_{init_epochs}_init_epochs/run_{run}'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    plots_dir = f'plots/loo_weighted_erm_5_runs_{init_epochs}_init_epochs/'
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
    seed = np.random.randint(100)
    print("SEED: ", seed)
    seeds_used.append(seed)
    write_to_csv(results_dir, f'seeds.csv', seeds_used)

    N_epochs = args.epochs
    
    show_notification("Start of run", f"Training LOO Weighted ERM with Waterbirds for {args.init_epochs} init epochs and {N_epochs} epochs.")

    np.random.seed(seed)
    torch.manual_seed(seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    wb = WBDataset(seed)
    train_data = wb.train_dataset
    train_loader= wb.trainloader 
    trainloader_eval = wb.trainloader_eval 
    trainloader_vars= wb.trainloader_vars
    val_loader = wb.val_loader 
    test_loader = wb.test_loader 

    train_indices = wb.train_dataset.indices
    train_group_labels = wb.group_array[train_indices]



    train_targets = get_loader_targets(trainloader_vars)
    N = len(train_loader.dataset)
    nc = 1  # number of classes. Check the shape of the logits to verify
  
    model = models.resnet50(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, wb.n_classes)

    model.cuda()
    weight_decay = 1e-4
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-4)# JTT hyperparameters

    for epoch in tqdm(range(1,init_epochs), "Init Epochs", total=init_epochs):
        train_loss, train_acc = run_epoch(model, opt, train_loader)
    residuals, logits = evaluate_train(model, opt, trainloader_eval)  # these are torch tensors
    assert torch.unique(residuals).numel() > 1, residuals
    vars = get_prediction_vars(model, trainloader_vars, weight_decay)
    loo_score = get_estimated_nll(residuals, torch.tensor(vars), logits, train_targets)
    assert torch.unique(loo_score).numel() > 1, loo_score
    group_counts, rwg_weights = get_group_frequencies(train_group_labels)
    plot_boxplot(trainloader_eval, loo_score, rwg_weights, f"{plots_dir}", f"{init_epochs}_init_epochs_WB_run_{run}")
    sampler = torch.utils.data.WeightedRandomSampler(loo_score, len(loo_score), replacement=True) # doesn't work for 1 as loo score is approaching zero as lam approaches 1.0
    resampled_train_loader = torch.utils.data.DataLoader(train_data, batch_size=4, sampler=sampler) # RWG had 2 but that's too small for BatchNorm

    model = models.resnet50(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, wb.n_classes)

    model.cuda()
    # opt = torch.optim.SGD(model.parameters(), lr=1e-5, momentum=0.9, weight_decay=1e0) # RWG hyperparameters it's 1e-0
    opt = torch.optim.SGD(model.parameters(), lr=1e-5, momentum=0.9, weight_decay=1e0) # RWG hyperparameters it's 1e-0
    # opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9, weight_decay=1e-3) # ERM hyperparameters 

    train_losses = []
    train_accs = []
    avg_val_accs = []
    waccs = []

    for epoch in tqdm(range(N_epochs), "Epochs", total=N_epochs):
        train_loss, train_acc = run_epoch(model, opt, resampled_train_loader)
        train_losses.append(train_loss)
        train_accs.append(train_acc)    

        _, avg_val_acc, wacc = evaluate_metrics(val_loader, model)
        avg_val_accs.append(avg_val_acc)
        waccs.append(wacc)

        write_to_csv(results_dir, f'loo_weighted_erm_train_losses_run_{run+1}.csv', train_losses)
        write_to_csv(results_dir, f'loo_weighted_erm_train_accs_run_{run+1}.csv', train_accs)
        write_to_csv(results_dir, f'loo_weighted_erm_val_accs_run_{run+1}.csv', avg_val_accs)
        write_to_csv(results_dir, f'loo_weighted_erm_val_waccs_run_{run+1}.csv', waccs)

        if wacc == 0.0:
            break
        torch.cuda.empty_cache()
    del model
    del opt
    torch.cuda.empty_cache()
    show_notification("Finished training", f"LOO weighted ERM has finished training run {run}/{N_runs}.")

show_notification("End of script", "LOO Weighted ERM finished successfully")

