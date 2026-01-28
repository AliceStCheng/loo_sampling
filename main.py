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
from celebA import CelebA
from plotting import plot_violinplot
from utils import get_group_frequencies
# from utils import get_group_frequencies
# from plotting import plot_boxplot, plot_group_means, plot_weight_distribution


"""
Runs and evaluates three different training algorithms on the 
Waterbirds dataset:
1. Empirical Risk Minimization (ERM)
2. Reweighting by Group (RWG)
3. Leave-One-Out Upsampling (LOUIS)

It handles data loading, model setup (ResNet50), training, evaluation.

"""

def main(args):
    N_runs = 1
    seeds_used = []

    # Plots and results saved here.
    # for run in range(N_runs):
    results_dir = f'Results/CelebA/{args.alg}/bs_{args.louis_batch_size}_lr_-5_l2_-1/'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    plots_dir = f'Plots/CelebA/{args.alg}/bs_{args.louis_batch_size}_lr_-5_l2_-1/'
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)


    seed = np.random.randint(100)
    print("SEED: ", seed)
    seeds_used.append(seed)
    write_to_csv(results_dir, f'seeds.csv', seeds_used)

    if args.alg == 'erm':
        print("\nRunning ERM\n")
        batch_size = 128
        N_epochs = 150
    elif args.alg == 'rwg':
        print("\nRunning RWG\n")
        batch_size = 32
        N_epochs = 100
    elif args.alg == 'louis':
        print("\nRunning LOUIS\n")
        batch_size = 128
        N_epochs = 100
    else:
        raise NotImplementedError
    
    show_notification("Start of run", f"Training on CelebA for {N_epochs}")

    np.random.seed(seed)
    torch.manual_seed(seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Dataloaders
    # wb = WBDataset(seed)
    # train_data = wb.train_dataset
    # train_loader= wb.trainloader 
    # trainloader_eval = wb.trainloader_eval 
    # trainloader_vars= wb.trainloader_vars
    # val_loader = wb.val_loader 
    # test_loader = wb.test_loader 

    # train_indices = wb.train_dataset.indices
    # train_group_labels = wb.group_array[train_indices]

    celeba = CelebA(seed, batch_size)
    train_data = celeba.train_dataset
    train_loader= celeba.trainloader 
    trainloader_eval = celeba.trainloader_eval 
    trainloader_vars= celeba.trainloader_vars
    val_loader = celeba.val_loader 
    test_loader = celeba.test_loader 

    train_indices = celeba.train_dataset.indices
    train_group_labels = celeba.group_array[train_indices]

    train_targets = get_loader_targets(trainloader_vars)
    N = len(train_loader.dataset)
    nc = 1  # number of classes. Check the shape of the logits to verify
    print("End of dataloading.")
    # LOUIS implementation - this is for 1 epoch
    if args.alg == 'louis':
        model = models.resnet50(pretrained=True)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, celeba.n_classes)

        model.cuda()
        weight_decay = 1e-1
        opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9, weight_decay=weight_decay)# JTT hyperparameters

        print("Start of louis.")
        train_loss, train_acc = run_epoch(model, opt, train_loader)
        residuals, logits = evaluate_train(model, opt, trainloader_eval)  # these are torch tensors
        assert torch.unique(residuals).numel() > 1, residuals
        vars = get_prediction_vars(model, trainloader_vars, weight_decay)
        loo_score = get_estimated_nll(residuals, torch.tensor(vars), logits, train_targets)
        assert torch.unique(loo_score).numel() > 1, loo_score
        group_counts, rwg_weights = get_group_frequencies(train_group_labels)
        plot_violinplot(trainloader_eval, loo_score, rwg_weights, plots_dir, 'louis_init_violin_plot')
        sampler = torch.utils.data.WeightedRandomSampler(loo_score, len(loo_score), replacement=True) # doesn't work for 1 as loo score is approaching zero as lam approaches 1.0
        resampled_train_loader = torch.utils.data.DataLoader(train_data, batch_size=args.louis_batch_size, sampler=sampler) # RWG had 2 but that's too small for BatchNorm # This is ERM batch size. Try JTT batch size too 

    model = models.resnet50(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, celeba.n_classes)
    model.cuda()
    
    if args.alg == 'erm':
        opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9, weight_decay=1e-1) # ERM hyperparameters 
    elif args.alg == 'rwg':
        group_counts, rwg_weights = get_group_frequencies(train_group_labels)
        sampler = torch.utils.data.WeightedRandomSampler(rwg_weights, len(rwg_weights), replacement=True) # doesn't work for 1 as loo score is approaching zero as lam approaches 1.0
        resampled_train_loader = torch.utils.data.DataLoader(train_data, batch_size=4, sampler=sampler) # RWG had 2 but that's too small for BatchNorm
        opt = torch.optim.SGD(model.parameters(), lr=1e-5, momentum=0.9, weight_decay=1e-1) # RWG 
    elif args.alg == 'louis':       
        opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9, weight_decay=1e-1) # ERM hyperparameters 


    train_losses = []
    train_accs = []
    avg_val_accs = []
    waccs = []
    avg_test_accs = []
    test_waccs = []
    print("Start of full training.")
    for epoch in tqdm(range(N_epochs), "Epochs", total=N_epochs):
        if args.alg == 'erm':
            train_loss, train_acc = run_epoch(model, opt, train_loader)
        else:
            train_loss, train_acc = run_epoch(model, opt, resampled_train_loader)
            
        train_losses.append(train_loss)
        train_accs.append(train_acc)    

        _, avg_val_acc, wacc, group_accs = evaluate_metrics(val_loader, model)
        _, avg_test_acc, test_wacc, = evaluate_metrics(test_loader, model)
        avg_val_accs.append(avg_val_acc)
        waccs.append(wacc)
        avg_test_accs.append(avg_test_acc)
        test_waccs.append(test_wacc)

        write_to_csv(results_dir, f'{args.alg}_losses.csv', train_losses)
        write_to_csv(results_dir, f'{args.alg}_val_accs.csv', avg_val_accs)
        write_to_csv(results_dir, f'{args.alg}_val_waccs.csv', waccs)
        write_to_csv(results_dir, f'{args.alg}_test_accs.csv', avg_test_accs)
        write_to_csv(results_dir, f'{args.alg}_test_waccs.csv', test_waccs)
        write_to_csv(results_dir, f'{args.alg}_train_accs.csv', train_accs)
        
    
        # torch.cuda.empty_cache()
        
    del model
    del opt
    torch.cuda.empty_cache()    
    show_notification("Finished training", f"{args.alg} has finished training.")

    show_notification("End of script", f"{args.alg} finished successfully")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ERM, RWG, or LOUIS on Waterbirds")
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=300, 
        help="Number of epochs (note: this is overridden by algorithm-specific configs)"
    )
    parser.add_argument(
        "--alg", 
        type=str, 
        default='erm', 
        choices=['erm', 'rwg', 'louis'], 
        help="Algorithm to run: 'erm', 'rwg', or 'louis'"
    )
    parser.add_argument(
        "--louis_batch_size", 
        type=int, 
        default=32, 
        help="For LOUIS; this is the batch size used for LOO scores."
    )
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = True
    main(args)
