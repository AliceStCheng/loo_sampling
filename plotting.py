import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import seaborn as sns
import pandas as pd
import os
import numpy as np

# # --- Global Setup for Publication-Quality Plots ---
# # Apply a style sheet suitable for academic papers
# plt.style.use('seaborn-v0_8-paper')

# # Set fonts and sizes to match a NeurIPS paper
# plt.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["Times", "DejaVu Serif", "Computer Modern Roman"],
#     "font.size": 8,                         # Base font size
#     "axes.labelsize": 8,
#     "axes.titlesize": 8,
#     "xtick.labelsize": 8,
#     "ytick.labelsize": 8,
#     "legend.fontsize": 7,                   # Legend can be slightly smaller
#     "figure.dpi": 300,                      # High resolution for print
# })
# # ----------------------------------------------------
# def set_iclr_style():
#     """Sets the style for conference-ready plots."""
#     # Use a clean and professional seaborn style
#     sns.set_theme(style="whitegrid")

#     # Update matplotlib's parameters for font sizes and line widths
#     plt.rcParams.update({
#         'font.family': 'serif',  # Use a serif font like Times New Roman
#         'font.size': 14,  # Base font size
#         'axes.labelsize': 16,  # X and Y axis labels
#         'axes.titlesize': 18,  # Plot title
#         'xtick.labelsize': 14,  # X tick labels
#         'ytick.labelsize': 14,  # Y tick labels
#         'legend.fontsize': 14,  # Legend font size
#         'lines.linewidth': 2.5,  # Line width
#         'lines.markersize': 8,  # Marker size
#     })
    
# set_iclr_style()

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import torch
import os

def plot_violinplot(trainloader_eval, loo_score, rwg_weights, foldername, filename, waterbirds=True):
    """
    Generates and saves a violin plot of LOO scores, grouped by category, 
    with mean RWG weights overlaid as horizontal lines.
    """
    # Extract group information from the dataset
    groups = [group for _, _, group in trainloader_eval.dataset]

    # Define group names for the Waterbirds dataset
    group_names = ['WB_W', 'LB_W', 'WB_L', 'LB_L']
    unique_tensor_tuples = sorted(list(set(tuple(t.tolist()) for t in groups)))
    group_map = {tensor_tuple: i for i, tensor_tuple in enumerate(unique_tensor_tuples)}
    group_ids = [group_map[tuple(t.tolist())] for t in groups]
    groups_tensor = torch.tensor(group_ids)
   
    # Get group labels and their counts for labeling the plot
    group_labels, group_counts = torch.unique(groups_tensor, return_counts=True)

    print(f"Unique Groups: {group_labels.tolist()}")
    print(f"Frequencies:   {group_counts.tolist()}")
    assert len(groups_tensor) == len(loo_score), "Mismatch between number of scores and groups"

    # Create a pandas DataFrame for easy plotting with seaborn
    df = pd.DataFrame({
        "LOO Score": loo_score / sum(loo_score).numpy(),
        "RWG weights": rwg_weights / sum(rwg_weights),
        "Group": groups_tensor.numpy()
    })

    # ax = sns.violinplot(x="Group", y="LOO Score", data=df, inner='quart', palette='muted')
    fig, ax = plt.subplots()

    # 2. Prepare data: Matplotlib needs a list of arrays, one for each group's scores
    unique_groups = sorted(df['Group'].unique())
    print(unique_groups)
    grouped_scores = [df['LOO Score'][df['Group'] == group] for group in unique_groups]
    parts = ax.violinplot(
        grouped_scores,
        )

    # for violin in ax.collections:      
    #   # This ensures the outline is gone, as requested previously
    #   violin.set_edgecolor('none')

    # for line in ax.lines:
    #     line.set_linewidth(1.2)

    # Calculate the mean RWG weight for each group to overlay on the plot
    group_rwg_weights = df.groupby('Group')['RWG weights'].mean()
    for i, rwg_weight in enumerate(group_rwg_weights):
        position = i + 1
        ax.hlines(
            y=rwg_weight, xmin=position - 0.4, xmax=position + 0.4,
            colors='red', linestyles='--', label='Mean RWG' if i == 0 else ""
        )
    # # Draw horizontal lines for the mean RWG weights
    # for i, rwg_weight in enumerate(group_rwg_weights):
    #     ax.hlines(
    #         y=rwg_weight, xmin=i - 0.4, xmax=i + 0.4,
    #         colors='red', linestyles='--', label='Mean RWG' if i == 0 else ""
    #     )
    
    # Add a legend for the RWG lines
    if not group_rwg_weights.empty:
        ax.legend()
    
    # --- Plot Customization ---
    # Set custom x-axis tick labels to include group names and counts
    x_tick_labels = [f'{name}\n(n={count})' for name, count in zip(group_names, group_counts)]
    # plt.xticks(ticks=ax.get_xticks(), labels=x_tick_labels)
    # ax.set_xticks(range(len(x_tick_labels))) 
    ax.set_xticks(np.arange(1, len(x_tick_labels) + 1))
    ax.set_xticklabels(x_tick_labels)
    # ax.set_xticklabels(labels=x_tick_labels)
    
    # Set titles and labels
    # ax.set_title("LOO Score Distribution by Group")
    ax.set_xlabel("Groups")
    ax.set_ylabel("Instance weights")
    
    # Improve aesthetics by removing top and right spines
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    # Create the output directory if it doesn't exist
    output_dir = f"{foldername}/violinplots/"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Save the plot
    plt.savefig(f"{output_dir}{filename}.pdf", dpi=300, bbox_inches='tight')
    plt.close() # Close the plot to free up memory

def plot_boxplot(trainloader_eval, loo_score, rwg_weights, foldername, filename, waterbirds=True):
    groups = [group for _, _, group in trainloader_eval.dataset]

    if waterbirds:
        unique_tensor_tuples = sorted(list(set(tuple(t.tolist()) for t in groups)))

    group_map = {tensor_tuple: i for i, tensor_tuple in enumerate(unique_tensor_tuples)}
    group_ids = [group_map[tuple(t.tolist())] for t in groups]
    groups_tensor = torch.tensor(group_ids)

    # Get group labels and counts once
    group_labels, group_counts = torch.unique(groups_tensor, return_counts=True)

    print(f"Unique Groups: {group_labels}")
    print(f"Frequencies:   {group_counts}")
    assert len(groups_tensor) == len(loo_score)

    group_names = ['WB_W', 'LB_W', 'WB_L', 'LB_L']

    df = pd.DataFrame({
        "LOO Score": loo_score / sum(loo_score).numpy(),
        "RWG weights": rwg_weights / sum(rwg_weights),
        "Group": groups_tensor.numpy()
    })

    fig, ax = plt.subplots()

    # 2. Prepare data: Matplotlib needs a list of arrays, one for each group's scores
    unique_groups = sorted(df['Group'].unique())
    grouped_scores = [df['LOO Score'][df['Group'] == group] for group in unique_groups]

    # 3. Plot with ax.violinplot instead of sns.violinplot
    # Add quantiles, medians, and extrema to mimic the box plot inside
    parts = ax.violinplot(
        grouped_scores,
        showmedians=True,
        showextrema=True,
        quantiles=[[0.25, 0.75] for _ in unique_groups] # Shows the IQR range
    )

    
    
    # plt.figure(figsize=(3.5, 2.8)) 
    ax = sns.boxplot(x="Group", y="LOO Score", data=df)

    group_rwg_weights = df.groupby('Group')['RWG weights'].mean()

    for i, rwg_weight in enumerate(group_rwg_weights):
        ax.hlines(
            y=rwg_weight, xmin=i - 0.4, xmax=i + 0.4,
            colors='red', linestyles='--', label='RWG' if i == 0 else ""
        )
    
    ax.legend()
    
    x_tick_labels = [f'{name}\n(n={count})' for name, count in zip(group_names, group_counts)]
    plt.xticks(ticks=ax.get_xticks(), labels=x_tick_labels)
    ax.set_title("LOO Scores by Group for Waterbirds")
    ax.set_xlabel("Group")
    ax.set_ylabel("LOO Score")
    # ax.grid(True, linestyle='--', alpha=0.6)
    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    
    # if not os.path.exists(f"{foldername}/boxplots/"):
    #     os.makedirs(f"{foldername}/boxplots/")

    # # Remove top and right borders for a cleaner look
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    # Save as a png vector file with tight bounding box
    plt.savefig(f"{foldername}/{filename}.png", bbox_inches='tight')
    plt.close()



def plot_accuracies(train_accs, avg_val_accs, waccs, save_path):
    # Set the figure size for a single column width
    # plt.figure(figsize=(3.5, 2.5))
    ax = plt.gca() # Get current axes

    # Use different markers and line styles for clarity and accessibility
    plt.plot(train_accs, label='Train Accuracy', linestyle='-')
    plt.plot(avg_val_accs, label='Val Accuracy', linestyle='--')
    plt.plot(waccs, label='Val Worst Group Acc.', linestyle=':')
    
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

    # Remove top and right borders
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)

    plt.tight_layout()
    # Save as a png vector file with tight bounding box
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def plot_group_means(epoch, means_history, stds_history, group_counts):

    if epoch >= 0:
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 7))

        # The x-axis is the number of epochs that have passed
        epochs_ran = range(1, epoch + 2)

        # Plot a line for each group
        for group_id in means_history:
            count = group_counts[group_id]
            # Convert lists to numpy arrays for plotting and calculations
            means = np.array(means_history[group_id])
            stds = np.array(stds_history[group_id])
            
            # Plot the mean line
            ax.plot(epochs_ran, means, label=f'Group {group_id} Mean, (n={count})', marker='o', markersize=4)
            
            # Add the shaded standard deviation area
            ax.fill_between(epochs_ran, means - stds, means + stds, alpha=0.2)

        # Add labels and a title
        ax.set_title(f'Mean LOO Score by Group (after Epoch {epoch + 1})', fontsize=16)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Mean LOO Score', fontsize=12)
        ax.legend(title='Groups')
        ax.grid(True)
        plt.savefig(f"plots/loo_mean_scores_waterbirds_ERM_params.png")
        # Display the plot
        
        
        # Close the figure to free up memory before the next loop iteration
        plt.close(fig)    

def plot_weight_distribution(model, epoch):
    weights = []
    layer_names = []
    for name, param in model.named_parameters():
        if 'weight' in name:
            weights.append(param.detach().cpu().numpy())
            layer_names.append(name)

    fig, axes = plt.subplots(len(weights), 1, figsize=(10, 2 * len(weights)), sharex=False)

    for i, (weight_data, layer_name) in enumerate(zip(weights, layer_names)):
        ax = axes[i]
        # Flatten the weight tensor to create a 1D array for the histogram
        flat_weights = weight_data.flatten()
        
        ax.hist(flat_weights, bins='auto', alpha=0.8, color='steelblue')
        ax.set_title(f'Layer: {layer_name} (shape: {list(weight_data.shape)})')
        ax.set_ylabel('Frequency')

        # Add mean and standard deviation as text on the plot
        mean = np.mean(flat_weights)
        std = np.std(flat_weights)
        ax.text(0.95, 0.85, f'Mean: {mean:.4f}\nStd: {std:.4f}', 
                ha='right', va='top', transform=ax.transAxes,
                bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5))

    axes[-1].set_xlabel('Weight Value')
    plt.tight_layout() 
    plt.savefig(f"plots/model_weights_waterbirds_epoch_{epoch}_ERM_params.png")

