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

from utils import get_group_frequencies
from plotting import plot_boxplot


"""
The goal here is to investigate how groups relate to the MPE's LOO score. Using RWG's hyperparameters, we used LOO score instead of RWG to reweight the instances.
"""

parser = argparse.ArgumentParser(description="Run ERM, but keeping track of the LOO score (no upsampling)")
parser.add_argument("--save_dir_name", type=str) #erm_hyperparameters_same_init
parser.add_argument("--epochs", type=int, default=1, help="Number of epochs")
args = parser.parse_args()

plot_dir = f"plots/" 
box_plot_dir = f"plots/boxplots/" 
results_dir = f'results/'
models_dir = f'models/'
if not os.path.exists(plot_dir):
    os.makedirs(plot_dir)
    os.makedirs(box_plot_dir)

if not os.path.exists(results_dir):
    os.makedirs(results_dir)
if not os.path.exists(models_dir):
    os.makedirs(models_dir)

print("\nRun ERM, but keeping track of the LOO score (no upsampling)\n")

# ***** Beginning of configurable section ***** 
# seed = 0
seed = np.random.randint(100, size=1)
print("SEED: ", seed)
train_noise = 0.25
N_epochs = args.epochs


# make all dirs here:
# os.makedirs("investigate_loo_waterbirds/results", exist_ok=True)
# os.makedirs("investigate_loo_waterbirds/plots", exist_ok=True)
# os.makedirs(f"investigate_loo_waterbirds/models/erm_with_LOO", exist_ok=True)
# ***** End of configurable section ***** 

show_notification("Start of run", f"Training ERM with Waterbirds")

np.random.seed(seed)
torch.manual_seed(seed)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

wb = WBDataset(device)
train_data = wb.train_dataset
train_loader= wb.trainloader 
trainloader_eval = wb.trainloader_eval 
trainloader_vars= wb.trainloader_vars
val_loader = wb.val_loader 
test_loader = wb.test_loader 

train_indices = wb.train_dataset.indices
train_group_labels = wb.group_array[train_indices]

model = models.resnet50(pretrained=True)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, wb.n_classes)

model.cuda()
weight_decay = 1e-3
# opt = torch.optim.Adam(model.parameters())
# opt = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9, weight_decay=weight_decay/len(train_data)) # MPE hyperparameters
opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9, weight_decay=weight_decay) # JTT hyperparameters from BalancingGroups
# scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.1)

train_targets = get_loader_targets(trainloader_vars)
N = len(train_loader.dataset)
nc = 1  # number of classes. Check the shape of the logits to verify
_, rwg_weights = get_group_frequencies(train_group_labels)

print("\n\n\nRunning the single Epoch with upweighting.\n\n\n")
train_loss, train_acc = run_epoch(model, opt, train_loader)
residuals, logits = evaluate_train(model, opt, trainloader_eval)  # these are torch tensors
# assert logits.shape == torch.Size([N])
vars = get_prediction_vars(model, trainloader_vars, weight_decay)
loo_score = get_estimated_nll(residuals, torch.tensor(vars), logits, train_targets, device)
plot_boxplot(trainloader_eval, loo_score, rwg_weights, plot_dir, "after_init_model.png")
assert False
sampler = torch.utils.data.WeightedRandomSampler(loo_score, len(loo_score), replacement=True) # doesn't work for 1 as loo score is approaching zero as lam approaches 1.0
train_loader = torch.utils.data.DataLoader(train_data, batch_size=128, sampler=sampler)

print("\n\n\nEnd of Singular Epoch.\n\n\n")

model = models.resnet50(pretrained=True)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, wb.n_classes)

model.cuda()
# opt = torch.optim.Adam(model.parameters())
opt = torch.optim.SGD(model.parameters(), lr=1e-5, momentum=0.9, weight_decay=0) # RWG hyperparameters

train_losses = []
train_accs = []
avg_val_accs = []
waccs = []
for epoch in tqdm(range(N_epochs), "Epochs", total=N_epochs):
    train_loss, train_acc = run_epoch(model, opt, train_loader)

    # scheduler.step() 
    train_losses.append(train_loss)
    train_accs.append(train_acc)    

    _, avg_val_acc, wacc = evaluate_metrics(val_loader, model)
    avg_val_accs.append(avg_val_acc)
    waccs.append(wacc)

    write_to_csv(f'results', 'erm_train_losses.csv', train_losses)
    write_to_csv(f'results', 'erm_train_accs.csv', train_accs)
    write_to_csv(f'results', 'erm_train_waccs.csv', waccs)


    plt.figure()
    plt.plot(train_accs)
    plt.plot(avg_val_accs)
    plt.plot(waccs)
    plt.legend(['train accuracy', 'val accuracy', 'val worst group accuracy'])
    plt.savefig(f"plots/loo_epoch_accs_waterbirds_{epoch+1}.png")
    plt.close()

    save_network(model, epoch, dir_path=f'models')

    # plt.close()
    torch.cuda.empty_cache()

show_notification("Finished training", "ERM has finished training")

show_notification("End of script", "Run finished successfully")