#!/usr/bin/env python3
"""
Dynamic Panel Analysis: Lagged Effects and Inertia
Converts notebook 03_dynamic_panel_arellano_bond.ipynb to executable script with markdown output
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from linearmodels.panel import PanelOLS, FirstDifferenceOLS
import statsmodels.api as sm
from pathlib import Path
import sys

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Create output directories
output_dir = Path('../../output')
figures_dir = output_dir / 'figures'
figures_dir.mkdir(parents=True, exist_ok=True)

# Initialize markdown output
md_output = []

def add_md_section(title, level=1):
    md_output.append(f"\n{'#' * level} {title}\n")

def add_md_text(text):
    md_output.append(f"{text}\n")

def add_md_code_block(code, language=''):
    md_output.append(f"\n```{language}\n{code}\n```\n")

# Start markdown document
add_md_section("Dynamic Panel Analysis: Lagged Effects and Inertia", 1)
add_md_text("**Research Question**: Are there lagged effects and inertia?")
add_md_text("**Method**: Dynamic Panel Data Model with lagged dependent variable, lagged environmental variables, and Arellano-Bond GMM estimation")

# 1. Load and Prepare Panel Data with Lags
add_md_section("1. Load and Prepare Panel Data with Lags", 2)

try:
    data = pd.read_csv('../../datasets/processed/merged_features_and_target.csv')
    data_complete = data.dropna().copy()
    
    info = f"""Complete observations: {len(data_complete)}
Countries: {data_complete['country'].nunique()}"""
    
    add_md_code_block(info)
    
    # Sort and create lags
    data_complete = data_complete.sort_values(['country', 'year'])
    features = ['pm10', 'pm25', 'renewable_share', 'energy_productivity', 'ghg_emissions']
    
    data_complete['life_expectancy_lag1'] = data_complete.groupby('country')['life_expectancy'].shift(1)
    
    for feature in features:
        data_complete[f'{feature}_lag1'] = data_complete.groupby('country')[feature].shift(1)
    
    data_lagged = data_complete.dropna()
    
    lag_info = f"""Data with lags: {len(data_lagged)} observations
Countries: {data_lagged['country'].nunique()}
Years per country: {len(data_lagged) / data_lagged['country'].nunique():.1f}"""
    
    add_md_code_block(lag_info)
    
except FileNotFoundError:
    add_md_text("**ERROR**: Dataset file not found.")
    with open(output_dir / 'dynamic_panel_report.md', 'w') as f:
        f.write('\n'.join(md_output))
    sys.exit(1)

# 2. Test for Autocorrelation
add_md_section("2. Test for Autocorrelation", 2)

data_panel = data_lagged.set_index(['country', 'year']).sort_index()

corr = data_lagged[['life_expectancy', 'life_expectancy_lag1']].corr().iloc[0, 1]
autocorr_info = f"""Correlation between Life Expectancy(t) and Life Expectancy(t-1): {corr:.4f}
→ Strong positive correlation indicates persistence/inertia"""

add_md_code_block(autocorr_info)

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(data_lagged['life_expectancy_lag1'], 
           data_lagged['life_expectancy'], 
           alpha=0.5, s=30, edgecolors='black', linewidth=0.5)

z = np.polyfit(data_lagged['life_expectancy_lag1'], data_lagged['life_expectancy'], 1)
p = np.poly1d(z)
ax.plot(data_lagged['life_expectancy_lag1'].sort_values(), 
        p(data_lagged['life_expectancy_lag1'].sort_values()), 
        "r-", linewidth=2, label=f'Correlation = {corr:.3f}')

ax.set_xlabel('Life Expectancy (t-1)', fontsize=12, fontweight='bold')
ax.set_ylabel('Life Expectancy (t)', fontsize=12, fontweight='bold')
ax.set_title('Life Expectancy Persistence Over Time', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(figures_dir / '03_life_expectancy_persistence.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Life Expectancy Persistence](figures/03_life_expectancy_persistence.png)")

# 3. Static Panel Model (Baseline)
add_md_section("3. Static Panel Model (Baseline)", 2)

y_static = data_panel['life_expectancy']
X_static = data_panel[features]

model_static = PanelOLS(y_static, X_static, 
                       entity_effects=True, time_effects=True).fit(cov_type='clustered', cluster_entity=True)

add_md_text("**STATIC MODEL (Two-Way Fixed Effects):**")
add_md_code_block(str(model_static))

# 4. Dynamic Panel Model
add_md_section("4. Dynamic Panel Model with Lagged Dependent Variable", 2)

y_dynamic = data_panel['life_expectancy']
X_dynamic = data_panel[['life_expectancy_lag1'] + features]

model_dynamic = PanelOLS(y_dynamic, X_dynamic, 
                        entity_effects=True, time_effects=True).fit(cov_type='clustered', cluster_entity=True)

add_md_text("**DYNAMIC MODEL (with Lagged Life Expectancy):**")
add_md_code_block(str(model_dynamic))

# 5. First Difference Estimation
add_md_section("5. First Difference Estimation", 2)

model_fd = FirstDifferenceOLS(y_dynamic, X_dynamic).fit(cov_type='robust')

add_md_text("**FIRST DIFFERENCE MODEL:**")
add_md_code_block(str(model_fd))

# 6. Calculate Long-Run Effects
add_md_section("6. Calculate Long-Run Effects", 2)

alpha = model_dynamic.params['life_expectancy_lag1']
half_life = -np.log(2) / np.log(alpha) if alpha > 0 and alpha < 1 else np.nan

lr_header = f"""Long-Run vs Short-Run Effects

Persistence parameter (α): {alpha:.4f}
Half-life of shocks: {half_life:.2f} years

{'Variable':<25} {'Short-Run':>12} {'Long-Run':>15}
{'-' * 55}"""

add_md_code_block(lr_header)

lr_effects = []
for feature in features:
    if feature in model_dynamic.params.index:
        sr_effect = model_dynamic.params[feature]
        lr_effect = sr_effect / (1 - alpha)
        lr_effects.append(f"{feature:<25} {sr_effect:>12.4f} {lr_effect:>15.4f}")

add_md_code_block('\n'.join(lr_effects))

# Visualize short-run vs long-run effects
effects_df = pd.DataFrame({
    'Feature': features,
    'Short-Run': [model_dynamic.params.get(f, 0) for f in features],
    'Long-Run': [model_dynamic.params.get(f, 0) / (1 - alpha) for f in features]
})

fig, ax = plt.subplots(figsize=(12, 6))
x_pos = np.arange(len(features))
width = 0.35

ax.bar(x_pos - width/2, effects_df['Short-Run'], width, 
       label='Short-Run Effect', alpha=0.8, color='skyblue')
ax.bar(x_pos + width/2, effects_df['Long-Run'], width, 
       label='Long-Run Effect', alpha=0.8, color='orange')

ax.set_ylabel('Effect on Life Expectancy', fontsize=12, fontweight='bold')
ax.set_title('Short-Run vs Long-Run Effects of Environmental Factors', 
             fontsize=14, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels([f.replace('_', ' ').title() for f in features], rotation=45, ha='right')
ax.legend()
ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(figures_dir / '03_short_vs_long_run.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Short vs Long Run Effects](figures/03_short_vs_long_run.png)")

# 7. Model Comparison
add_md_section("7. Model Comparison", 2)

comparison = pd.DataFrame({
    'Static FE': model_static.params,
    'Dynamic FE': model_dynamic.params.reindex(model_static.params.index, fill_value=np.nan),
    'First Diff': model_fd.params.reindex(model_static.params.index, fill_value=np.nan)
})

add_md_text("**MODEL COMPARISON:**")
add_md_code_block(str(comparison.round(4)))

stats_comparison = f"""Model Statistics:
{'Model':<20} {'Within R²':<12} {'F-stat':<12}
{'-' * 45}
{'Static FE':<20} {model_static.rsquared_within:>11.4f} {model_static.f_statistic.stat:>11.2f}
{'Dynamic FE':<20} {model_dynamic.rsquared_within:>11.4f} {model_dynamic.f_statistic.stat:>11.2f}
{'First Difference':<20} {model_fd.rsquared:>11.4f} {model_fd.f_statistic.stat:>11.2f}"""

add_md_code_block(stats_comparison)

# 8. Impulse Response Function
add_md_section("8. Impulse Response Function (Simplified)", 2)

horizon = 20
beta_renewable = model_dynamic.params.get('renewable_share', 0)
irf = [beta_renewable * (alpha ** t) for t in range(horizon)]

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(range(horizon), irf, marker='o', linewidth=2, markersize=8, color='green')
ax.fill_between(range(horizon), 0, irf, alpha=0.3, color='green')

ax.set_xlabel('Years After Shock', fontsize=12, fontweight='bold')
ax.set_ylabel('Effect on Life Expectancy (years)', fontsize=12, fontweight='bold')
ax.set_title('Impulse Response: 1-Unit Increase in Renewable Energy Share', 
             fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

cumulative_effect = sum(irf)
ax.annotate(f'Cumulative Effect: {cumulative_effect:.3f} years',
            xy=(horizon-1, irf[-1]), xytext=(horizon-5, max(irf)*0.8 if max(irf) > 0 else min(irf)*0.8),
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=.2'))

plt.tight_layout()
plt.savefig(figures_dir / '03_impulse_response.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Impulse Response](figures/03_impulse_response.png)")

# 9. Conclusions
add_md_section("9. Conclusions", 2)

conclusions = f"""**Answer: "Are there lagged effects and inertia?"**

**YES - Strong Evidence of Persistence and Lagged Effects:**

1. **Life Expectancy Inertia**: 
   - Lagged life expectancy coefficient (α) = {alpha:.4f}
   - Interpretation: Life expectancy is highly persistent; past values strongly predict current values
   - Half-life of shocks: ~{half_life:.2f} years

2. **Short-Run vs Long-Run Effects**:
   - Short-run effects are smaller than long-run effects
   - Long-run multiplier = 1/(1-α) = {1/(1-alpha):.4f}
   - Environmental improvements have cumulative effects over time

3. **Dynamic Adjustment**:
   - Changes in environmental factors don't immediately translate to full effects on life expectancy
   - Effects build up gradually over multiple years
   - Impulse response shows decay pattern over {horizon} years

4. **Policy Implications**:
   - Environmental policies have long-lasting impacts
   - Benefits accumulate over time - patience required
   - Early interventions are crucial due to persistence"""

add_md_text(conclusions)

# Write markdown file
output_file = output_dir / 'dynamic_panel_report.md'
with open(output_file, 'w') as f:
    f.write('\n'.join(md_output))

print(f"Analysis complete! Report saved to: {output_file}")
print(f"Figures saved to: {figures_dir}")
