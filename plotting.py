import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import seaborn as sns
import pandas as pd
import os
import numpy as np


def plot_violinplot(trainloader_eval, loo_score, rwg_weights, foldername, filename, group_names):
    """
    Generates and saves a violin plot of LOO scores, grouped by category, 
    with mean RWG weights overlaid as copmarison.
    """
    # Extract group information from the dataset
    groups = [group for _, _, group in trainloader_eval.dataset]

    # Define group names for the Waterbirds dataset
    # group_names = ['WB_W', 'LB_W', 'WB_L', 'LB_L']
    # group_names = [
    #     'Non-Blond\nFemale', # (0, 0)
    #     'Blond\nFemale',     # (1, 0)
    #     'Non-Blond\nMale',   # (0, 1) 
    #     'Blond\nMale'        # (1, 1) - Typically the smallest/hardest group
    # ]
    unique_tensor_tuples = sorted(list(set(tuple(t.tolist()) for t in groups)))
    group_map = {tensor_tuple: i for i, tensor_tuple in enumerate(unique_tensor_tuples)}
    group_ids = [group_map[tuple(t.tolist())] for t in groups]
    groups_tensor = torch.tensor(group_ids)
   
    # Get group labels and their counts for labeling the plot
    group_labels, group_counts = torch.unique(groups_tensor, return_counts=True)

    # print(f"Unique Groups: {group_labels.tolist()}")
    # print(f"Frequencies:   {group_counts.tolist()}")
    assert len(groups_tensor) == len(loo_score), "Mismatch between number of scores and groups"

    # Create a pandas DataFrame for easy plotting with seaborn
    df = pd.DataFrame({
        "LOO Score": loo_score / sum(loo_score).numpy(),
        "RWG weights": rwg_weights / sum(rwg_weights),
        "Group": groups_tensor.numpy()
    })

    fig, ax = plt.subplots()

    unique_groups = sorted(df['Group'].unique())
    print(unique_groups)
    grouped_scores = [df['LOO Score'][df['Group'] == group] for group in unique_groups]
    parts = ax.violinplot(
        grouped_scores,
        )

    # Calculate the mean RWG weight for each group to overlay on the plot
    group_rwg_weights = df.groupby('Group')['RWG weights'].mean()
    for i, rwg_weight in enumerate(group_rwg_weights):
        position = i + 1
        ax.hlines(
            y=rwg_weight, xmin=position - 0.4, xmax=position + 0.4,
            colors='red', linestyles='--', label='Mean RWG' if i == 0 else ""
        )
   
    if not group_rwg_weights.empty:
        ax.legend()

    x_tick_labels = [f'{name}\n(n={count})' for name, count in zip(group_names, group_counts)]
    ax.set_xticks(np.arange(1, len(x_tick_labels) + 1))
    ax.set_xticklabels(x_tick_labels)
  
    ax.set_xlabel("Groups")
    ax.set_ylabel("Instance weights")
    
    plt.tight_layout()

    plt.savefig(f"{foldername}{filename}.pdf", dpi=300, bbox_inches='tight')
    plt.close() 


def plot_accuracies(train_accs, avg_val_accs, waccs, save_path):
   
    ax = plt.gca() # Get current axes

    # Use different markers and line styles for clarity and accessibility
    plt.plot(train_accs, label='Train Accuracy', linestyle='-')
    plt.plot(avg_val_accs, label='Val Accuracy', linestyle='--')
    plt.plot(waccs, label='Val Worst Group Acc.', linestyle=':')
    
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)


    plt.tight_layout()
    # Save as a png vector file with tight bounding box
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


