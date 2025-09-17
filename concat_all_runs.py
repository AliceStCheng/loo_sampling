import pandas as pd
import glob
import re

# Use a glob pattern to find all relevant json files
file_paths = glob.glob('results/jtt_hyperparameters_kfac/loo_stats_epoch_*.json')

# A list to hold the individual DataFrames
all_run_data = []

for path in file_paths:
    # --- 1. Extract run number from the filename using regex ---
    # This pattern looks for 'run_' followed by one or more digits
    match = re.search(r'epoch_(\d+)', path)
    if not match:
        continue # Skip files that don't match the pattern
    epoch_number = int(match.group(1))

    # --- 2. Load the JSON into a DataFrame ---
    # 'orient="index"' correctly interprets your keys ('10', '20') as rows
    temp_df = pd.read_json(path, orient='index')

    # --- 3. Add metadata from the filename ---
    temp_df['epoch'] = epoch_number  # Add the run number as a new column
    
    # The batch numbers ('10', '20') are the index, let's make them a column
    temp_df.reset_index(inplace=True)
    temp_df.rename(columns={'index': 'batch'}, inplace=True)
    
    all_run_data.append(temp_df)

# --- 4. Concatenate all DataFrames into one ---
df = pd.concat(all_run_data, ignore_index=True)

# Display the first few rows of the combined DataFrame
print(df.head())
if 'idx' in df.columns:
    df = df.drop(columns=['idx'])
print(df.head())
df.to_csv("results/jtt_hyperparameters_kfac/loo_summary_across_5_runs.csv")