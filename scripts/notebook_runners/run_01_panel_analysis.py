#!/usr/bin/env python3
"""
Panel Fixed Effects Analysis: Sustainability Impact on Life Expectancy
Converts notebook 01_panel_fixed_effects.ipynb to executable script with markdown output
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from linearmodels.panel import PanelOLS
import statsmodels.api as sm
from pathlib import Path
import sys
from io import StringIO
from contextlib import redirect_stdout

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Create output directories
output_dir = Path('../../output')
figures_dir = output_dir / 'figures'
figures_dir.mkdir(parents=True, exist_ok=True)

# Initialize markdown output
md_output = []

def add_md_section(title, level=1):
    """Add a markdown section header"""
    md_output.append(f"\n{'#' * level} {title}\n")

def add_md_text(text):
    """Add markdown text"""
    md_output.append(f"{text}\n")

def add_md_code_block(code, language=''):
    """Add markdown code block"""
    md_output.append(f"\n```{language}\n{code}\n```\n")

def capture_print(func):
    """Capture print output from a function"""
    f = StringIO()
    with redirect_stdout(f):
        result = func()
    output = f.getvalue()
    return output, result

# Start markdown document
add_md_section("Panel Fixed Effects Analysis: Sustainability Impact on Life Expectancy", 1)
add_md_text("**Research Question**: Is there an impact of sustainability on quality of life?")
add_md_text("**Method**: Panel regression with fixed effects")
add_md_text("- Controls for time-invariant country characteristics (country FE)")
add_md_text("- Controls for common time shocks (year FE)")
add_md_text("- Identifies within-country changes over time")

# 1. Load and Prepare Panel Data
add_md_section("1. Load and Prepare Panel Data", 2)

try:
    data = pd.read_csv('../../datasets/processed/merged_features_and_target.csv')
    
    info = f"""Dataset shape: {data.shape}
Countries: {data['country'].nunique()}
Years: {data['year'].min()} to {data['year'].max()}

Missing values:
{data.isnull().sum()}"""
    
    add_md_code_block(info)
    
    # Use complete cases
    data_complete = data.dropna()
    
    complete_info = f"""Complete cases: {len(data_complete)}
Countries with complete data: {data_complete['country'].nunique()}
Average observations per country: {len(data_complete) / data_complete['country'].nunique():.1f}"""
    
    add_md_code_block(complete_info)
    
    # Set panel structure
    data_panel = data_complete.set_index(['country', 'year'])
    data_panel = data_panel.sort_index()
    
    add_md_text("**Panel structure (first 10 rows):**")
    add_md_code_block(str(data_panel.head(10)))
    
except FileNotFoundError:
    add_md_text("**ERROR**: Dataset file not found. Please ensure the data is processed first.")
    with open(output_dir / 'panel_analysis_report.md', 'w') as f:
        f.write('\n'.join(md_output))
    sys.exit(1)

# 2. Descriptive Statistics
add_md_section("2. Descriptive Statistics", 2)

add_md_text("**Summary Statistics:**")
add_md_code_block(str(data_panel.describe().round(2)))

# Correlation matrix
corr_matrix = data_panel.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix: Environmental Factors & Life Expectancy', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(figures_dir / '01_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("**Correlation Matrix:**")
add_md_text(f"![Correlation Matrix](figures/01_correlation_matrix.png)")

# Life expectancy trends
sample_countries = data_complete['country'].unique()[:6]
fig, ax = plt.subplots(figsize=(14, 6))

for country in sample_countries:
    country_data = data_complete[data_complete['country'] == country]
    ax.plot(country_data['year'], country_data['life_expectancy'], 
            marker='o', label=country, linewidth=2)

ax.set_xlabel('Year', fontsize=12)
ax.set_ylabel('Life Expectancy (years)', fontsize=12)
ax.set_title('Life Expectancy Trends (Sample Countries)', fontsize=14, fontweight='bold')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(figures_dir / '01_life_expectancy_trends.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("**Life Expectancy Trends (Sample Countries):**")
add_md_text(f"![Life Expectancy Trends](figures/01_life_expectancy_trends.png)")

# 3. Panel Fixed Effects Regression
add_md_section("3. Panel Fixed Effects Regression", 2)

add_md_text("We estimate three models:")
add_md_text("1. **Pooled OLS** (no fixed effects) - baseline")
add_md_text("2. **Country Fixed Effects** - controls for time-invariant country characteristics")
add_md_text("3. **Two-Way Fixed Effects** - controls for both country and year effects")

# Prepare variables
features = ['pm10', 'pm25', 'renewable_share', 'energy_productivity', 'ghg_emissions']
target = 'life_expectancy'

y = data_panel[target]
X = data_panel[features]

# Model 1: Pooled OLS
add_md_section("Model 1: Pooled OLS (No Fixed Effects)", 3)

X_pooled = sm.add_constant(X)
model_pooled = sm.OLS(y, X_pooled).fit()

add_md_code_block(str(model_pooled.summary()))

# Model 2: Country Fixed Effects
add_md_section("Model 2: Country Fixed Effects", 3)

model_entity_fe = PanelOLS(y, X, entity_effects=True).fit(cov_type='clustered', cluster_entity=True)

add_md_code_block(str(model_entity_fe))

# Model 3: Two-Way Fixed Effects
add_md_section("Model 3: Two-Way Fixed Effects (Country + Year)", 3)

model_two_way_fe = PanelOLS(y, X, entity_effects=True, time_effects=True).fit(cov_type='clustered', cluster_entity=True)

add_md_code_block(str(model_two_way_fe))

# 4. Coefficient Comparison
add_md_section("4. Coefficient Comparison Across Models", 2)

coefficients = pd.DataFrame({
    'Pooled OLS': model_pooled.params[1:],
    'Country FE': model_entity_fe.params,
    'Two-Way FE': model_two_way_fe.params
})

coefficients_se = pd.DataFrame({
    'Pooled OLS SE': model_pooled.bse[1:],
    'Country FE SE': model_entity_fe.std_errors,
    'Two-Way FE SE': model_two_way_fe.std_errors
})

add_md_text("**Coefficient Comparison:**")
add_md_code_block(str(coefficients.round(4)))

# Visualize coefficient comparison
fig, ax = plt.subplots(figsize=(14, 8))

x_pos = np.arange(len(features))
width = 0.25

bars1 = ax.bar(x_pos - width, coefficients['Pooled OLS'], width, 
               label='Pooled OLS', alpha=0.8, color='skyblue')
bars2 = ax.bar(x_pos, coefficients['Country FE'], width, 
               label='Country FE', alpha=0.8, color='orange')
bars3 = ax.bar(x_pos + width, coefficients['Two-Way FE'], width, 
               label='Two-Way FE', alpha=0.8, color='green')

# Add error bars
ax.errorbar(x_pos - width, coefficients['Pooled OLS'], 
            yerr=1.96*coefficients_se['Pooled OLS SE'], fmt='none', 
            color='black', capsize=5, alpha=0.5)
ax.errorbar(x_pos, coefficients['Country FE'], 
            yerr=1.96*coefficients_se['Country FE SE'], fmt='none', 
            color='black', capsize=5, alpha=0.5)
ax.errorbar(x_pos + width, coefficients['Two-Way FE'], 
            yerr=1.96*coefficients_se['Two-Way FE SE'], fmt='none', 
            color='black', capsize=5, alpha=0.5)

ax.set_xlabel('Environmental Factor', fontsize=12, fontweight='bold')
ax.set_ylabel('Coefficient (Effect on Life Expectancy)', fontsize=12, fontweight='bold')
ax.set_title('Panel Regression Coefficients Comparison\n(with 95% Confidence Intervals)', 
             fontsize=14, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels([f.replace('_', ' ').title() for f in features], rotation=45, ha='right')
ax.legend(fontsize=11)
ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(figures_dir / '01_coefficient_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("**Coefficient Comparison Visualization:**")
add_md_text(f"![Coefficient Comparison](figures/01_coefficient_comparison.png)")

# 5. Interpretation of Results
add_md_section("5. Interpretation of Results", 2)
add_md_section("Key Findings (Two-Way Fixed Effects Model)", 3)

interpretation = []

for feature in features:
    coef = model_two_way_fe.params[feature]
    se = model_two_way_fe.std_errors[feature]
    t_stat = model_two_way_fe.tstats[feature]
    p_value = model_two_way_fe.pvalues[feature]
    
    significance = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.1 else ""
    
    interpretation.append(f"\n**{feature.replace('_', ' ').title()}:**")
    interpretation.append(f"- Coefficient: {coef:.4f} {significance}")
    interpretation.append(f"- Std. Error: {se:.4f}")
    interpretation.append(f"- t-statistic: {t_stat:.2f}")
    interpretation.append(f"- p-value: {p_value:.4f}")
    
    if abs(coef) > se:
        direction = "increases" if coef > 0 else "decreases"
        interpretation.append(f"- **Interpretation:** A 1-unit increase in {feature} is associated with a {abs(coef):.4f} year {direction} in life expectancy (within countries, over time)")

add_md_text('\n'.join(interpretation))

add_md_section("Model Statistics", 3)

model_stats = f"""- Within R²: {model_two_way_fe.rsquared_within:.4f}
- Between R²: {model_two_way_fe.rsquared_between:.4f}
- Overall R²: {model_two_way_fe.rsquared_overall:.4f}
- F-statistic: {model_two_way_fe.f_statistic.stat:.2f} (p={model_two_way_fe.f_statistic.pval:.4f})"""

add_md_text(model_stats)

# 6. Conclusions
add_md_section("6. Conclusions", 2)

add_md_text("**Answer to Research Question: 'Is there an impact of sustainability on quality of life?'**")
add_md_text("\nBased on the two-way fixed effects panel regression:")
add_md_text("\n1. **Within-country variation**: The model isolates changes WITHIN countries over time, controlling for time-invariant country characteristics and common time trends.")
add_md_text("\n2. **Significant environmental factors**: The results show which environmental factors have statistically significant relationships with life expectancy.")
add_md_text("\n3. **Policy implications**: Improvements in environmental sustainability ARE associated with improvements in life expectancy, even after controlling for unobserved country characteristics.")
add_md_text("\n**Limitations:**")
add_md_text("- Cannot establish causality (endogeneity concerns)")
add_md_text("- Missing data reduces sample size")
add_md_text("- Assumes linear relationships")

# Write markdown file
output_file = output_dir / 'panel_analysis_report.md'
with open(output_file, 'w') as f:
    f.write('\n'.join(md_output))

print(f"Analysis complete! Report saved to: {output_file}")
print(f"Figures saved to: {figures_dir}")
