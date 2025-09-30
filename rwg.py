import argparse
import numpy as np
import torch
import os
import matplotlib.pyplot as plt

import torch.nn as nn
from torchvision import models
from train_epoch import run_epoch
from utils import save_network, write_to_csv, show_notification, evaluate_metrics, get_loader_targets
from tqdm import tqdm
from waterbirds import WBDataset

from utils import get_group_frequencies


parser = argparse.ArgumentParser(description="Running RWG.")
parser.add_argument("--save_dir_name", type=str, default='test') 
parser.add_argument("--epochs", type=int, default=300, help="Number of epochs")
args = parser.parse_args()

print("\nRunning RWG.\n")


N_runs = 5
seeds_used = []
for run in range(N_runs):

    results_dir = f'results/with_test/rwg_5_runs/run_{run}'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    seed = np.random.randint(100)
    print("SEED: ", seed)
    seeds_used.append(seed)
    write_to_csv(results_dir, f'seeds.csv', seeds_used)
    
    N_epochs = args.epochs

    show_notification("Start of run", f"Training RWG with Waterbirds  for {N_epochs}")

    np.random.seed(seed)
    torch.manual_seed(seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    wb = WBDataset(seed, batch_size=2)
    assert wb.batch_size == 2
    train_data = wb.train_dataset
    val_loader = wb.val_loader 
    test_loader = wb.test_loader 

    train_indices = wb.train_dataset.indices
    train_group_labels = wb.group_array[train_indices]

    group_counts, rwg_weights = get_group_frequencies(train_group_labels)

    sampler = torch.utils.data.WeightedRandomSampler(rwg_weights, len(rwg_weights), replacement=True) # doesn't work for 1 as loo score is approaching zero as lam approaches 1.0
    resampled_train_loader = torch.utils.data.DataLoader(train_data, batch_size=2, sampler=sampler)

    model = models.resnet50(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, wb.n_classes)

    model.cuda()
    opt = torch.optim.SGD(model.parameters(), lr=1e-5, momentum=0.9, weight_decay=1e-0) # RWG hyperparameters

    train_losses = []
    train_accs = []
    avg_val_accs = []
    waccs = []
    avg_test_accs = []
    test_waccs = []

    for epoch in tqdm(range(N_epochs), "Epochs", total=N_epochs):
        train_loss, train_acc = run_epoch(model, opt, resampled_train_loader)
        train_losses.append(train_loss)
        train_accs.append(train_acc)    

        _, avg_val_acc, wacc = evaluate_metrics(val_loader, model)
        _, avg_test_acc, test_wacc = evaluate_metrics(test_loader, model)
        avg_val_accs.append(avg_val_acc)
        waccs.append(wacc)
        avg_test_accs.append(avg_test_acc)
        test_waccs.append(test_wacc)

        write_to_csv(results_dir, f'rwg_train_losses_run_{run+1}.csv', train_losses)
        write_to_csv(results_dir, f'rwg_train_accs_run_{run+1}.csv', train_accs)
        write_to_csv(results_dir, f'rwg_val_accs_run_{run+1}.csv', avg_val_accs)
        write_to_csv(results_dir, f'rwg_val_waccs_run_{run+1}.csv', waccs)
        write_to_csv(results_dir, f'rwg_test_accs_run_{run+1}.csv', avg_test_accs)
        write_to_csv(results_dir, f'rwg_test_waccs_run_{run+1}.csv', test_waccs)

        if len(waccs) >= 2 and waccs[-2:] == [0, 0]:
            break
        torch.cuda.empty_cache()
    del model
    del opt
    torch.cuda.empty_cache()
    show_notification("Finished training", f"RWG has finished training run {run}/{N_runs}.")

    
show_notification("End of script", "RWG finished successfully.")

