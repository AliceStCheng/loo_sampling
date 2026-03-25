import os
import glob
import re
import torch
import numpy as np
import matplotlib.pyplot as plt
from celebA import CelebA
from utils import get_group_frequencies

def extract_sort_key(filename):
    # Regex to extract Epoch and Batch number for correct sorting
    match = re.search(r'epoch_(\d+)_batch_(\d+)', filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    return 0, 0

def main():
    # --- CONFIG ---
    RESULTS_DIR = 'Results/CelebA/pretraining_batches_JTT_hyperparam'
    PLOTS_DIR = 'Plots/CelebA/pretraining_batches_JTT_hyperparam'
    GROUP_NAMES =[
        'Non-Blond\nFemale', # (0, 0)
        'Blond\nFemale',     # (1, 0)
        'Non-Blond\nMale',   # (0, 1) 
        'Blond\nMale'        # (1, 1) - Typically the smallest/hardest group
    ]
    SEED = 90
    # --------------

    # 1. Load Data
    print("Loading dataset metadata...")
    wb = CelebA(SEED)
    # Get group labels for every training point (N=4785)
    train_group_labels = wb.group_array[wb.train_dataset.indices]

    # 2. Read Files
    file_pattern = os.path.join(RESULTS_DIR, 'loo_diagnostics_epoch_*_batch_*.pt')
    files = sorted(glob.glob(file_pattern), key=extract_sort_key)
    
    if not files:
        print("No files found.")
        return

    print(f"Reading {len(files)} checkpoints...")
    loo_history = []
    time_labels = []

    for f in files:
        data = torch.load(f, map_location='cpu')
        
        if isinstance(data, dict):
            scores = data['loo_scores']
        else:
            scores = data
            
        loo_history.append(scores.numpy())
        
        e, b = extract_sort_key(f)
        time_labels.append(f"e{e}-b{b}")

    # Shape: (N_samples, T_timesteps)
    loo_matrix = np.stack(loo_history, axis=1)

    # --- TICK LOGIC ---
    # Find indices where label ends in "-b0" (Start of Epoch)
    tick_indices = [i for i, label in enumerate(time_labels) if label.endswith('-b0')]
    
    # Fallback if no batch 0s found
    if not tick_indices:
        tick_indices = np.arange(0, len(time_labels), 5)
    
    tick_labels = [time_labels[i] for i in tick_indices]
    x_range = np.arange(len(time_labels))

    # ==========================================
    # PART A: Generate 4 Individual Plots
    # ==========================================
    print("Generating individual plots...")
    
    # Define colors for the groups (Standard matplotlib cycle)
    colors = ['C0', 'C1', 'C2', 'C3'] 

    for g_id, group_name in enumerate(GROUP_NAMES):
        plt.figure(figsize=(10, 6)) 
        
        # Filter data
        mask = (train_group_labels == g_id)
        group_data = loo_matrix[mask]
        
        if len(group_data) > 0:
            # Alpha logic: More transparency for larger groups
            alpha_val = 0.05 if len(group_data) > 500 else 0.2
            
            # Plot Trajectories
            plt.plot(x_range, group_data.T, color=colors[g_id], alpha=alpha_val)
            
            # Plot Median
            median = np.median(group_data, axis=0)
            plt.plot(x_range, median, color='black', linestyle='--', linewidth=2.5, label='Median')

        plt.title(f"{group_name} (n={len(group_data)})")
        plt.ylabel("LOO Score")
        plt.xlabel("Training Time")
        
        # Set Ticks
        plt.xticks(tick_indices, tick_labels, rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save
        save_path = os.path.join(PLOTS_DIR, f"loo_evolution_{group_name}.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved {save_path}")

    # ==========================================
    # PART B: Generate 1 Combined Plot (1x4)
    # ==========================================
    print("Generating combined plot...")
    
    fig, axes = plt.subplots(1, 4, figsize=(24, 6), sharey=True)
    
    for g_id, group_name in enumerate(GROUP_NAMES):
        ax = axes[g_id]
        
        # Filter data
        mask = (train_group_labels == g_id)
        group_data = loo_matrix[mask]
        
        if len(group_data) > 0:
            # Same alpha logic
            alpha_val = 0.05 if len(group_data) > 500 else 0.2
            
            # Plot
            ax.plot(x_range, group_data.T, color=colors[g_id], alpha=alpha_val)
            
            # Median
            median = np.median(group_data, axis=0)
            ax.plot(x_range, median, color='black', linestyle='--', linewidth=2)

        ax.set_title(f"{group_name} (n={len(group_data)})")
        ax.grid(True, alpha=0.3)
        
        # Set ticks for every subplot
        ax.set_xticks(tick_indices)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right')
        
        if g_id == 0:
            ax.set_ylabel("LOO Score")
        else:
            ax.set_xlabel("Training Time")

    plt.tight_layout()
    save_path_combined = os.path.join(PLOTS_DIR, "loo_evolution_COMBINED.png")
    plt.savefig(save_path_combined, dpi=150)
    print(f"Saved {save_path_combined}")
    plt.close()

if __name__ == "__main__":
    main()