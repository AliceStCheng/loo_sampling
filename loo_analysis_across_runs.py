import pandas as pd
import numpy as np
import ast
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

from plotting import set_iclr_style


set_iclr_style()

list_columns = ['loo_score', 'kl_divergence', 'pointwise_loss']
converters = {col: ast.literal_eval for col in list_columns}

df = pd.read_csv("results/loo_summary_across_5_runs.csv", converters=converters)


if 'idx' in df.columns:
    df = df.drop(columns=['idx'])

for col in list_columns:
    if col == 'kl_divergence':
        continue
    df[f'{col}_mean'] = df[col].apply(np.mean)
    df[f'{col}_std'] = df[col].apply(np.std)

# Group by the 'run' column and calculate the mean for all numeric metrics
run_to_analyze = 1
single_run_df = df[df['run'] == run_to_analyze]
print(single_run_df)


# print(single_run_df['kl_divergence'])

sns.set_theme(style="whitegrid")
# palette = sns.color_palette("tab10", n_colors=df['run'].nunique())
runs = df['run'].unique()
palette = sns.color_palette("colorblind", n_colors=len(runs))
linestyles = ['-', '--', ':', '-.']
markers = ['o', 's', '^', 'D']


# --- Plot 1: KL Divergence ---
plt.figure(figsize=(12, 7))
# plt.title('KL Divergence Over Training', fontsize=16)
for i, run_number in enumerate(runs):
    run_df = df[df['run'] == run_number]
    plt.plot(range(len(run_df)), run_df['kl_divergence'], label=f'Run {run_number}', color=palette[i])
plt.xlabel('Number of Batches', fontsize=12)
plt.ylabel('KL Divergence')
plt.legend(title='Run')
plt.savefig('plots/summary_across_5_runs/kl_divergence.png', dpi=300)
plt.show()


# Plot 2: Pointwise Loss
plt.figure(figsize=(12, 7))
# plt.title('Pointwise Loss Over Training', fontsize=16)
for i, run_number in enumerate(runs):
    run_df = df[df['run'] == run_number]
    color = palette[i]
    plt.plot(range(len(run_df)), run_df['pointwise_loss_mean'], label=f'Run {run_number}', color=color)
    plt.fill_between(range(len(run_df)),
                     run_df['pointwise_loss_mean'] - run_df['pointwise_loss_std'],
                     run_df['pointwise_loss_mean'] + run_df['pointwise_loss_std'],
                     alpha=0.2, color=color)
plt.xlabel('Number of Batches', fontsize=12)
plt.ylabel('Loss')
plt.legend(title='Run')
plt.savefig('plots/summary_across_5_runs/pointwise_losses.png', dpi=300)
plt.show()

# Plot 3: LOO Score
plt.figure(figsize=(12, 7))
# plt.title('Mean Leave-One-Out Score Over Training', fontsize=16)
for i, run_number in enumerate(runs):
    run_df = df[df['run'] == run_number]
    color = palette[i]
    plt.plot(range(len(run_df)), run_df['loo_score_mean'], label=f'Run {run_number}', color=color)
    plt.fill_between(range(len(run_df)),
                     run_df['loo_score_mean'] - run_df['loo_score_std'],
                     run_df['loo_score_mean'] + run_df['loo_score_std'],
                     alpha=0.2, color=color)
plt.xlabel('Number of Batches', fontsize=12)
plt.ylabel('LOO Score')
plt.legend(title='Run')
plt.savefig('plots/summary_across_5_runs/loo_scores.png', dpi=300)
plt.show()

# Shapiro-Wilk Test
plt.figure(figsize=(12, 7))
# plt.title('Normality Test p-values for LOO Score', fontsize=16)
for i, run_number in enumerate(runs):
    run_df = df[df['run'] == run_number].copy()
    
    shapiro_p_values = []
    # Calculate p-values for this specific run
    for index, row in run_df.iterrows():
        if len(row['loo_score']) >= 3: # Shapiro-Wilk needs at least 3 samples
            shapiro_p_values.append(stats.shapiro(row['loo_score']).pvalue)
    
    # FIX 2 (applied here as well): Define steps based on the number of results
    steps = range(len(shapiro_p_values))
    plt.plot(steps, shapiro_p_values, label=f'Run {run_number}', color=palette[i])

plt.axhline(y=0.05, color='r', linestyle=':', label='Significance Level (α=0.05)')
plt.xlabel('Number of Batches', fontsize=12)
plt.ylabel('Shapiro-Wilk p-value (log scale)', fontsize=12)

# FIX 1: Use a logarithmic scale to see very small p-values
plt.yscale('log')

plt.legend(title='Run')
plt.savefig('plots/summary_across_5_runs/normality_pvalue.png', dpi=300)
plt.show()


# Anderson-Darling Normality Test
plt.figure(figsize=(12, 7))
# plt.title('Anderson-Darling Normality Test', fontsize=16)
sample_data_for_setup = df['loo_score'].iloc[0]
if len(sample_data_for_setup) > 7:
    initial_result = stats.anderson(sample_data_for_setup, dist='norm')
    # Critical values are for significance levels [15%, 10%, 5%, 2.5%, 1%]
    ad_critical_value_5_percent = initial_result.critical_values[2]
    plt.axhline(y=ad_critical_value_5_percent, color='r', linestyle=':', label='5% Critical Value')

for i, run_number in enumerate(runs):
    run_df = df[df['run'] == run_number].copy()
    
    # Calculate the test statistic for this specific run
    ad_statistics = []
    for index, row in run_df.iterrows():
        if len(row['loo_score']) > 7:
            ad_statistics.append(stats.anderson(row['loo_score'], dist='norm').statistic)
    
    # FIX: Define steps INSIDE the loop based on the number of results for the CURRENT run
    steps = range(len(ad_statistics))
    plt.plot(steps, ad_statistics, label=f'Run {run_number}', color=palette[i])

plt.xlabel('Number of Batches', fontsize=12)
plt.ylabel('Test Statistic', fontsize=12)
plt.legend(title='Run')
plt.savefig('plots/summary_across_5_runs/anderson_darling.png', dpi=300)
plt.show()