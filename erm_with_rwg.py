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
from plotting import plot_boxplot, plot_group_means, plot_weight_distribution


"""
The goal here is to investigate how groups relate to the MPE's LOO score. Using RWG's hyperparameters, we used LOO score instead of RWG to reweight the instances.
"""

parser = argparse.ArgumentParser(description="Run ERM, but keeping track of the LOO score (no upsampling)")
parser.add_argument("--save_dir_name", type=str, default='test') #erm_hyperparameters_same_init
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
# seed = 1
seed = np.random.randint(100)
print("SEED: ", seed)
N_epochs = args.epochs


# ***** End of configurable section ***** 

show_notification("Start of run", f"Training ERM with Waterbirds")

np.random.seed(seed)
torch.manual_seed(seed)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

wb = WBDataset(device, seed)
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
weight_decay = 1e-4
# opt = torch.optim.Adam(model.parameters())
# opt = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9, weight_decay=weight_decay/len(train_data)) # MPE hyperparameters
opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9, weight_decay=1e-3) # ERM hyperparameters from BalancingGroups
# opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=weight_decay) # JTT hyperparameters from BalancingGroups
# scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.1)

train_targets = get_loader_targets(trainloader_vars)
N = len(train_loader.dataset)
nc = 1  # number of classes. Check the shape of the logits to verify
group_counts, rwg_weights = get_group_frequencies(train_group_labels)

# print("\n\n\nRunning the single Epoch with upweighting.\n\n\n")
# train_loss, train_acc = run_epoch(model, opt, train_loader)
residuals, logits = evaluate_train(model, opt, trainloader_eval)  # these are torch tensors
# # assert logits.shape == torch.Size([N])
vars = get_prediction_vars(model, trainloader_vars, weight_decay)
loo_score = get_estimated_nll(residuals, torch.tensor(vars), logits, train_targets)
plot_boxplot(trainloader_eval, loo_score, rwg_weights, plot_dir, "after_init_model_test_with_modified_WB.png")
# sampler = torch.utils.data.WeightedRandomSampler(loo_score, len(loo_score), replacement=True) # doesn't work for 1 as loo score is approaching zero as lam approaches 1.0
# train_loader = torch.utils.data.DataLoader(train_data, batch_size=128, sampler=sampler)
# print("\n\n\nEnd of Singular Epoch.\n\n\n")



normalised_rwg_weights = rwg_weights/sum(rwg_weights)

# ks_test = kstest(normalized_loo, 'norm', args=(normalized_loo.mean(), normalized_loo.std()))
# kl_divergence = torch.sum(normalised_rwg_weights*torch.log(normalised_rwg_weights/normalized_loo))

# model = models.resnet50(pretrained=True)
# num_ftrs = model.fc.in_features
# model.fc = nn.Linear(num_ftrs, wb.n_classes)

# model.cuda()
# opt = torch.optim.SGD(model.parameters(), lr=1e-5, momentum=0.9, weight_decay=0) # RWG hyperparameters

N_runs = 5
all_runs_kl_history = []
for run in range(N_runs):



# mean_loo = []
# std_loo = []

    seed = np.random.randint(100)
    model = models.resnet50(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, wb.n_classes)

    model.cuda()
    # weight_decay = 1e-4
    # opt = torch.optim.Adam(model.parameters())
    # opt = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9, weight_decay=weight_decay/len(train_data)) # MPE hyperparameters
    opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9, weight_decay=1e-3) # ERM hyperparameters from BalancingGroups

    train_losses = []
    train_accs = []
    avg_val_accs = []
    waccs = []
    group_labels_unique = np.unique(train_group_labels).tolist()
    means_history = {group_id: [] for group_id in group_labels_unique}
    stds_history = {group_id: [] for group_id in group_labels_unique}
    kl_divs_across_epochs = []
    loo_scores_across_epochs = []
    for epoch in tqdm(range(N_epochs), "Epochs", total=N_epochs):
        train_loss, train_acc, loo_stats = run_epoch(model, opt, train_loader, trainloader_eval, trainloader_vars, weight_decay, train_targets, normalised_rwg_weights, run)
        all_runs_kl_history.append(kl_divs_across_epochs)
        plot_weight_distribution(model, epoch)
        # scheduler.step() 
        train_losses.append(train_loss)
        train_accs.append(train_acc)    

        _, avg_val_acc, wacc = evaluate_metrics(val_loader, model)
        avg_val_accs.append(avg_val_acc)
        waccs.append(wacc)
        # residuals, logits = evaluate_train(model, opt, trainloader_eval)  # these are torch tensors
        # vars = get_prediction_vars(model, trainloader_vars, weight_decay)
        # loo_score = get_estimated_nll(residuals, torch.tensor(vars), logits, train_targets, device)

        
        group_labels = np.unique(train_group_labels).tolist()
        for group_id in group_labels_unique:
            mask = (train_group_labels == group_id)
            scores_in_group = loo_score[mask]

            if scores_in_group.numel() > 0:
                mean_val = scores_in_group.mean().item()
                std_val = scores_in_group.std().item()
                # Append the new values instead of overwriting
                means_history[group_id].append(mean_val)
                stds_history[group_id].append(std_val)


        
        # normalized_loo = loo_score/sum(loo_score)
        # kl_divergence = F.kl_div(normalized_loo.log(), normalised_rwg_weights, reduction='sum')
        
        # kl_divs_across_epochs.extend(kl_divs)
        # loo_scores_across_epochs.extend(loo_score)
        # print(kl_divs)

        # plt.figure()
        # # plt.title(f'KL Divergence of the LOO Score Against RWG Weights (after Epoch {epoch + 1})', fontsize=16)
        # plt.xlabel('N * 10 Batches')
        # plt.ylabel('KL-divergence')
        # plt.plot(kl_divs)
        # plt.savefig(f"plots/loo_kl_div_waterbirds_across_batches_epoch_{epoch}.png")
        # plt.close()
        
        write_to_csv(f'results', f'erm_train_losses_run_{run+1}.csv', train_losses)
        write_to_csv(f'results', f'erm_train_kl_divs_run_{run+1}.csv', loo_stats['kl_divergence'])
        write_to_csv(f'results', f'erm_train_rev_kl_divs_run_{run+1}.csv', loo_stats['reverse_kl_divergence'])
        write_to_csv(f'results', f'erm_train_loo_score_run_{run+1}.csv', loo_stats['loo_score'])
        write_to_csv(f'results', f'erm_train_accs_run_{run+1}.csv', train_accs)
        write_to_csv(f'results', f'erm_train_waccs_run_{run+1}.csv', waccs)

        # plot_boxplot(trainloader_eval, loo_score, rwg_weights, plot_dir, f"loo_box_plots__run_{run+1}_epoch_{epoch}_ERM_params.png")
        # plot_group_means(epoch, means_history, stds_history, group_counts)

        # plt.figure()
        # plt.plot(train_accs)
        # plt.plot(avg_val_accs)
        # plt.plot(waccs)
        # plt.legend(['train accuracy', 'val accuracy', 'val worst group accuracy'])
        # plt.savefig(f"plots/loo_epoch_accs_waterbirds.png")
        # plt.close()

        # save_network(model, epoch, dir_path=f'models')

        # plt.close()
        torch.cuda.empty_cache()

    # plt.figure()
    #     # plt.title(f'KL Divergence of the LOO Score Against RWG Weights (after Epoch {epoch + 1})', fontsize=16)
    # plt.xlabel('Batches')
    # plt.ylabel('KL-divergence')
    # plt.plot(kl_divs_across_epochs)
    # plt.savefig(f"plots/loo_kl_div_waterbirds_across_batches_all_{args.epochs}_epochs.png")
    # plt.close()
    # write_to_csv(f'results', 'loo_scores_across_batches.csv', loo_scores_across_epochs)
    show_notification("Finished training", "ERM has finished training one epoch.")

show_notification("End of script", "Run finished successfully")

print("\nGenerating aggregated KL divergence plot...")

# Convert the list of lists to a NumPy array for easier calculations
kl_data = np.array(all_runs_kl_history)

# Calculate statistics across the runs (along axis=0)
mean_kl = np.mean(kl_data, axis=0)
q1_kl = np.percentile(kl_data, 25, axis=0)  # 25th percentile (Q1)
q3_kl = np.percentile(kl_data, 75, axis=0)  # 75th percentile (Q3)

# Create the Plot
plt.figure(figsize=(12, 7))
epochs_axis = range(N_epochs)

# Plot the mean line
plt.plot(epochs_axis, mean_kl, label='Mean KL Divergence', color='royalblue', linewidth=2)

# Create the shaded interquartile range (IQR)
plt.fill_between(epochs_axis, q1_kl, q3_kl, color='royalblue', alpha=0.2, label='Interquartile Range (IQR)')

# Formatting
plt.title(f'KL Divergence Over Epochs (Mean and IQR of {N_runs} Runs)', fontsize=16)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Mean KL Divergence per Epoch', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig(f"{plot_dir}/aggregated_kl_divergence_{N_runs}_runs.png")
plt.show()

print("Plot saved.")