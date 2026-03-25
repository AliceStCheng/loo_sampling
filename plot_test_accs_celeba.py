import os
import glob
import re
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchvision import models
import torch.nn as nn
from celebA import CelebA 

def extract_sort_key(filename):
    match = re.search(r'epoch_(\d+)_batch_(\d+)', filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    return 0, 0

def get_test_accuracy_pointwise(model, loader, device):
    model.eval()
    correct_mask = []
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            preds = outputs.argmax(dim=1)
            correct_mask.append((preds == y).cpu())
    return torch.cat(correct_mask).numpy().astype(int)

def main():
    # --- CONFIG ---
    # The folder where .pt files are
    CHECKPOINT_DIR = 'Results/CelebA/pretraining_batches_JTT_hyperparam' 
    PLOTS_DIR = 'Plots/CelebA/pretraining_batches_JTT_hyperparam'
    
    # Standard CelebA Order
    GROUP_NAMES = ['Non-Blond Female', 'Blond Female', 'Non-Blond Male', 'Blond Male']
    SEED = 90
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    # --------------

    if not os.path.exists(PLOTS_DIR):
        os.makedirs(PLOTS_DIR)

    # 1. Setup Data
    print("Loading Test Data...")
    wb = CelebA(SEED)
    test_loader = wb.test_loader
    test_group_labels = wb.group_array[wb.test_dataset.indices].numpy()

    # 2. Find Files
    print(f"Looking for files in {CHECKPOINT_DIR}...")
    all_files = glob.glob(os.path.join(CHECKPOINT_DIR, '*.pt'))
    
    # FILTER: Exclude the loo_diagnostics files, keep only models
    # We assume model files DO NOT have "loo_diagnostics" in the name.
    model_files = [f for f in all_files if "loo_diagnostics" not in os.path.basename(f)]
    
    # Sort them
    model_files = sorted(model_files, key=extract_sort_key)

    if not model_files:
        print("\nCRITICAL ERROR: No model files found!")
        print(f"Total .pt files in folder: {len(all_files)}")
        if len(all_files) > 0:
            print(f"Example file found: {os.path.basename(all_files[0])}")
            print("It looks like you only have 'loo_diagnostics' files.")
            print("Did you save the model state_dict during training? (e.g. model_epoch_0_batch_0.pt)")
        return

    print(f"Found {len(model_files)} model checkpoints. Starting evaluation...")

    # 3. Evaluation Loop
    acc_history = [] 
    time_labels = []

    model = models.resnet50(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, wb.n_classes)
    model.to(DEVICE)

    for f in tqdm(model_files):
        try:
            checkpoint = torch.load(f, map_location=DEVICE)
            
            # Smart Loading
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            elif isinstance(checkpoint, dict) and 'fc.weight' in checkpoint:
                 model.load_state_dict(checkpoint)
            elif hasattr(checkpoint, 'state_dict'):
                model.load_state_dict(checkpoint.state_dict())
            else:
                # If we loaded a diagnostic dictionary by accident
                if 'loo_scores' in checkpoint:
                    print(f"Skipping {os.path.basename(f)} (It's a diagnostic file)")
                    continue

            # Run Eval
            pointwise_acc = get_test_accuracy_pointwise(model, test_loader, DEVICE)
            acc_history.append(pointwise_acc)
            
            e, b = extract_sort_key(f)
            time_labels.append(f"e{e}-b{b}")
            
        except Exception as e:
            print(f"\nFailed to load {os.path.basename(f)}: {e}")

    if not acc_history:
        print("No valid models could be loaded. Exiting.")
        return

    acc_matrix = np.stack(acc_history, axis=1)

    # --- PLOTTING LOGIC ---
    tick_indices = [i for i, label in enumerate(time_labels) if label.endswith('-b0')]
    if not tick_indices:
        tick_indices = np.arange(0, len(time_labels), 5)
    tick_labels = [time_labels[i] for i in tick_indices]
    x_range = np.arange(len(time_labels))

    # PLOT 1: Pointwise
    print("Generating Pointwise Plots...")
    for g_id, group_name in enumerate(GROUP_NAMES):
        plt.figure(figsize=(12, 6))
        
        mask = (test_group_labels == g_id)
        group_data = acc_matrix[mask] 
        
        if len(group_data) > 0:
            # Mean Line
            group_mean = np.mean(group_data, axis=0)
            plt.plot(x_range, group_mean, color=f'C{g_id}', linewidth=3, label='Mean Accuracy')
            
            # Pointwise Jitter
            N_points, T_steps = group_data.shape
            X_grid = np.tile(x_range, (N_points, 1))
            jitter = np.random.uniform(-0.05, 0.05, size=group_data.shape)
            Y_grid = group_data + jitter
            
            plt.scatter(X_grid.flatten(), Y_grid.flatten(), 
                       color=f'C{g_id}', alpha=0.005, s=1)

        plt.title(f"Test Accuracy: {group_name} (n={len(group_data)})")
        plt.ylabel("Accuracy (0=Wrong, 1=Right)")
        plt.xlabel("Training Time")
        plt.xticks(tick_indices, tick_labels, rotation=45)
        plt.ylim(-0.1, 1.1)
        plt.legend(loc='center right')
        
        save_path = os.path.join(PLOTS_DIR, f"acc_pointwise_{group_name.replace(' ', '_').replace(chr(10),'')}.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved {save_path}")

    # PLOT 2: Mean Accuracy
    print("Generating Mean Accuracy Plot...")
    plt.figure(figsize=(12, 8))
    for g_id, group_name in enumerate(GROUP_NAMES):
        mask = (test_group_labels == g_id)
        group_data = acc_matrix[mask]
        if len(group_data) > 0:
            mean_acc = np.mean(group_data, axis=0)
            plt.plot(x_range, mean_acc, label=f"{group_name.replace(chr(10),' ')}", linewidth=2.5)

    plt.title("Mean Test Accuracy by Group over Time")
    plt.xlabel("Training Time")
    plt.ylabel("Accuracy")
    plt.xticks(tick_indices, tick_labels, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)
    plt.savefig(os.path.join(PLOTS_DIR, "acc_mean_evolution.png"), dpi=150)
    print("Done!")

if __name__ == "__main__":
    main()