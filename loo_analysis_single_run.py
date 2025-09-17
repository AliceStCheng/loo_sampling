import pandas as pd
import numpy as np
import ast
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

from plotting import set_iclr_style


set_iclr_style()

# --- Data Loading and Preparation ---

# Define columns that contain string-formatted lists and create converters
list_columns = ['loo_score', 'kl_divergence', 'pointwise_loss']
converters = {col: ast.literal_eval for col in list_columns}

# Read the dataset for a single run
df = pd.read_csv("results/jtt_hyperparameters_kfac/loo_summary.csv", converters=converters)

# Optional: Drop 'idx' column if it exists
if 'idx' in df.columns:
    df = df.drop(columns=['idx'])

# Calculate the mean and standard deviation for list-based columns
for col in list_columns:
    if col == 'kl_divergence':
        continue # kl_divergence is not a list of lists, so skip
    df[f'{col}_mean'] = df[col].apply(np.mean)
    df[f'{col}_std'] = df[col].apply(np.std)

# Set the plot style
sns.set_theme(style="whitegrid")


# --- Plot 1: KL Divergence ---
plt.figure(figsize=(12, 7))
plt.plot(range(len(df)), df['kl_divergence'], label='KL Divergence')
plt.xlabel('Number of Iterations (10s of Batches)', fontsize=12)
plt.ylabel('KL Divergence')
plt.legend()
plt.savefig('plots/jtt_hyperparameters_kfac/kl_divergence.png', dpi=300)
plt.show()


# --- Plot 2: Pointwise Loss ---
plt.figure(figsize=(12, 7))
# Plot the mean loss
plt.plot(range(len(df)), df['pointwise_loss_mean'], label='Mean Pointwise Loss')
# Add a shaded region for the standard deviation
plt.fill_between(range(len(df)),
                 df['pointwise_loss_mean'] - df['pointwise_loss_std'],
                 df['pointwise_loss_mean'] + df['pointwise_loss_std'],
                 alpha=0.2)
plt.xlabel('Number of Iterations (10s of Batches)', fontsize=12)
plt.ylabel('Loss')
plt.legend()
plt.savefig('plots/jtt_hyperparameters_kfac/pointwise_losses.png', dpi=300)
plt.show()


# --- Plot 3: LOO Score ---
plt.figure(figsize=(12, 7))
# Plot the mean LOO score
plt.plot(range(len(df)), df['loo_score_mean'], label='Mean LOO Score')
# Add a shaded region for the standard deviation
plt.fill_between(range(len(df)),
                 df['loo_score_mean'] - df['loo_score_std'],
                 df['loo_score_mean'] + df['loo_score_std'],
                 alpha=0.2)
plt.xlabel('Number of Iterations (10s of Batches)', fontsize=12)
plt.ylabel('LOO Score')
plt.legend()
plt.savefig('plots/jtt_hyperparameters_kfac/loo_scores.png', dpi=300)
plt.show()


# --- Plot 4: Shapiro-Wilk Normality Test for LOO Score ---
plt.figure(figsize=(12, 7))
shapiro_p_values = []
# Calculate p-value for each list of LOO scores
for index, row in df.iterrows():
    # Shapiro-Wilk test requires at least 3 samples
    if len(row['loo_score']) >= 3:
        p_value = stats.shapiro(row['loo_score']).pvalue
        shapiro_p_values.append(p_value)

# Plot the p-values over time
plt.plot(range(len(shapiro_p_values)), shapiro_p_values, label='Shapiro-Wilk p-value')
plt.axhline(y=0.05, color='r', linestyle=':', label='Significance Level (α=0.05)')
plt.xlabel('Number of Iterations (10s of Batches)', fontsize=12)
plt.ylabel('Shapiro-Wilk p-value (log scale)', fontsize=12)
plt.yscale('log') # Use a logarithmic scale to see very small p-values
plt.legend()
plt.savefig('plots/jtt_hyperparameters_kfac/normality_pvalue.png', dpi=300)
plt.show()


# --- Plot 5: Anderson-Darling Normality Test for LOO Score ---
plt.figure(figsize=(12, 7))
ad_statistics = []
# Calculate the test statistic for each list of LOO scores
for index, row in df.iterrows():
    # Anderson-Darling test requires more than 7 samples
    if len(row['loo_score']) > 7:
        statistic = stats.anderson(row['loo_score'], dist='norm').statistic
        ad_statistics.append(statistic)

# Plot the critical value line if data is available
if not df.empty and len(df['loo_score'].iloc[0]) > 7:
    initial_result = stats.anderson(df['loo_score'].iloc[0], dist='norm')
    # Critical values are for significance levels [15%, 10%, 5%, 2.5%, 1%]
    ad_critical_value_5_percent = initial_result.critical_values[2]
    plt.axhline(y=ad_critical_value_5_percent, color='r', linestyle=':', label='5% Critical Value')

# Plot the test statistics over time
plt.plot(range(len(ad_statistics)), ad_statistics, label='Anderson-Darling Statistic')
plt.xlabel('Number of Iterations (10s of Batches)', fontsize=12)
plt.ylabel('Test Statistic', fontsize=12)
plt.legend()
plt.savefig('plots/jtt_hyperparameters_kfac/anderson_darling.png', dpi=300)
plt.show()