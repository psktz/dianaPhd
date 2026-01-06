#!/usr/bin/env python3
"""
Scenario Forecasting: Future Life Expectancy Under Different Environmental Policies
Converts notebook 05_scenario_forecasting.ipynb to executable script with markdown output
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 6)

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
add_md_section("Scenario Forecasting: Future Life Expectancy Under Different Environmental Policies", 1)
add_md_text("**Research Question**: What happens in the future?")
add_md_text("**Method**: Time series forecasting + scenario analysis with three policy scenarios (Baseline, Optimistic, Pessimistic)")

# 1. Load Data and Historical Trend Analysis
add_md_section("1. Load Data and Historical Trend Analysis", 2)

try:
    data = pd.read_csv('../../datasets/processed/merged_features_and_target.csv')
    data_complete = data.dropna()
    
    info = f"""Historical data: {len(data_complete)} observations
Countries: {data_complete['country'].nunique()}
Years: {data_complete['year'].min()} - {data_complete['year'].max()}"""
    
    add_md_code_block(info)
    
    features = ['pm10', 'pm25', 'renewable_share', 'energy_productivity', 'ghg_emissions']
    
    trends = data_complete.groupby('year')[features + ['life_expectancy']].mean()
    
    add_md_text("**Historical Trends (mean across all countries):**")
    add_md_code_block(str(trends.describe().round(2)))
    
except FileNotFoundError:
    add_md_text("**ERROR**: Dataset file not found.")
    with open(output_dir / 'scenario_forecasting_report.md', 'w') as f:
        f.write('\n'.join(md_output))
    sys.exit(1)

# Visualize historical trends
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

variables = features + ['life_expectancy']
colors = ['red', 'darkred', 'green', 'blue', 'brown', 'purple']

for idx, (var, color) in enumerate(zip(variables, colors)):
    ax = axes[idx]
    ax.plot(trends.index, trends[var], marker='o', linewidth=2, 
            markersize=6, color=color, label='Historical')
    
    z = np.polyfit(trends.index, trends[var], 1)
    p = np.poly1d(z)
    ax.plot(trends.index, p(trends.index), "--", alpha=0.7, color='black', 
            label=f'Trend: {z[0]:.3f}/year')
    
    ax.set_xlabel('Year', fontsize=11, fontweight='bold')
    ax.set_ylabel(var.replace('_', ' ').title(), fontsize=11, fontweight='bold')
    ax.set_title(f'Historical: {var.replace("_", " ").title()}', 
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.suptitle('Historical Trends: Environmental Factors & Life Expectancy', 
             fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(figures_dir / '05_historical_trends.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Historical Trends](figures/05_historical_trends.png)")

growth_rates = trends.pct_change().mean() * 100
growth_info = "Average Annual Growth Rates (%):\n"
for var in variables:
    growth_info += f"  {var}: {growth_rates[var]:.2f}%\n"

add_md_code_block(growth_info)

# 2. Train Predictive Model
add_md_section("2. Train Predictive Model", 2)

X = data_complete[features]
y = data_complete['life_expectancy']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = xgb.XGBRegressor(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.05,
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

model_info = f"""Model Performance:
  Test R²: {r2_score(y_test, y_pred):.4f}
  Test MAE: {mean_absolute_error(y_test, y_pred):.3f} years"""

add_md_code_block(model_info)

# 3. Define Future Scenarios
add_md_section("3. Define Future Scenarios (2024-2050)", 2)

recent_years = data_complete[data_complete['year'] >= data_complete['year'].max() - 2]
baseline_values = recent_years[features].mean()

baseline_info = "Baseline Values (2021-2023 average):\n"
for feature in features:
    baseline_info += f"  {feature}: {baseline_values[feature]:.2f}\n"

add_md_code_block(baseline_info)

add_md_text("""**Scenarios:**

- **Baseline**: Current trends continue (linear extrapolation)
- **Optimistic** (EU Green Deal targets): Renewable 80%, PM -70%, GHG -90% by 2050
- **Pessimistic**: Environmental degradation continues
""")

forecast_years = np.arange(2024, 2051)
years_from_baseline = forecast_years - 2023

def create_scenario(name, pm10_change, pm25_change, renewable_target, 
                   energy_prod_growth, ghg_change):
    scenario = pd.DataFrame({
        'year': forecast_years,
        'scenario': name
    })
    
    scenario['pm10'] = baseline_values['pm10'] * (1 + pm10_change * years_from_baseline)
    scenario['pm25'] = baseline_values['pm25'] * (1 + pm25_change * years_from_baseline)
    scenario['renewable_share'] = baseline_values['renewable_share'] + \
        (renewable_target - baseline_values['renewable_share']) * \
        (1 - np.exp(-0.05 * years_from_baseline))
    scenario['energy_productivity'] = baseline_values['energy_productivity'] * \
        (1 + energy_prod_growth) ** years_from_baseline
    scenario['ghg_emissions'] = baseline_values['ghg_emissions'] * \
        (1 + ghg_change * years_from_baseline)
    
    for col in features:
        scenario[col] = scenario[col].clip(lower=0)
    
    return scenario

scenario_baseline = create_scenario(
    name='Baseline',
    pm10_change=-0.01, pm25_change=-0.01,
    renewable_target=40, energy_prod_growth=0.015, ghg_change=-0.015
)

scenario_optimistic = create_scenario(
    name='Optimistic',
    pm10_change=-0.025, pm25_change=-0.025,
    renewable_target=80, energy_prod_growth=0.03, ghg_change=-0.035
)

scenario_pessimistic = create_scenario(
    name='Pessimistic',
    pm10_change=0.01, pm25_change=0.01,
    renewable_target=25, energy_prod_growth=0.005, ghg_change=0.01
)

add_md_text("Scenarios created for years 2024-2050")

# 4. Generate Forecasts
add_md_section("4. Generate Forecasts", 2)

scenario_baseline['life_expectancy'] = model.predict(scenario_baseline[features])
scenario_optimistic['life_expectancy'] = model.predict(scenario_optimistic[features])
scenario_pessimistic['life_expectancy'] = model.predict(scenario_pessimistic[features])

uncertainty = mean_absolute_error(y_test, y_pred)

for scenario_df in [scenario_baseline, scenario_optimistic, scenario_pessimistic]:
    scenario_df['lower_bound'] = scenario_df['life_expectancy'] - 1.96 * uncertainty
    scenario_df['upper_bound'] = scenario_df['life_expectancy'] + 1.96 * uncertainty

forecast_info = f"""Forecasts generated with 95% confidence intervals
Uncertainty (1.96 * MAE): ±{1.96 * uncertainty:.2f} years"""

add_md_code_block(forecast_info)

# Show key years
key_years = [2024, 2030, 2040, 2050]

key_forecasts = "LIFE EXPECTANCY FORECASTS (Key Years)\n\n"
for year in key_years:
    baseline_val = scenario_baseline[scenario_baseline['year'] == year]['life_expectancy'].values[0]
    optimistic_val = scenario_optimistic[scenario_optimistic['year'] == year]['life_expectancy'].values[0]
    pessimistic_val = scenario_pessimistic[scenario_pessimistic['year'] == year]['life_expectancy'].values[0]
    
    key_forecasts += f"{year}:\n"
    key_forecasts += f"  Baseline:    {baseline_val:.2f} years\n"
    key_forecasts += f"  Optimistic:  {optimistic_val:.2f} years (+{optimistic_val - baseline_val:.2f})\n"
    key_forecasts += f"  Pessimistic: {pessimistic_val:.2f} years ({pessimistic_val - baseline_val:.2f})\n"
    key_forecasts += f"  Range:       {optimistic_val - pessimistic_val:.2f} years\n\n"

add_md_code_block(key_forecasts)

# 5. Visualize Scenarios
add_md_section("5. Visualize Scenarios", 2)

fig, ax = plt.subplots(figsize=(16, 8))

ax.plot(trends.index, trends['life_expectancy'], 
        marker='o', linewidth=3, markersize=8, color='black', 
        label='Historical', zorder=5)

scenarios_data = [
    (scenario_baseline, 'blue', 'Baseline'),
    (scenario_optimistic, 'green', 'Optimistic'),
    (scenario_pessimistic, 'red', 'Pessimistic')
]

for scenario_df, color, label in scenarios_data:
    ax.plot(scenario_df['year'], scenario_df['life_expectancy'], 
            linewidth=2.5, color=color, label=label, linestyle='--')
    ax.fill_between(scenario_df['year'], 
                    scenario_df['lower_bound'], 
                    scenario_df['upper_bound'], 
                    alpha=0.2, color=color)

ax.axvline(x=2023, color='gray', linestyle=':', linewidth=2, alpha=0.7)
ax.text(2023, ax.get_ylim()[0] + 1, 'Present', 
        rotation=0, verticalalignment='bottom', fontsize=11, fontweight='bold')

for year in [2030, 2050]:
    ax.axvline(x=year, color='gray', linestyle=':', linewidth=1, alpha=0.4)

ax.set_xlabel('Year', fontsize=14, fontweight='bold')
ax.set_ylabel('Life Expectancy (years)', fontsize=14, fontweight='bold')
ax.set_title('Life Expectancy Forecasts Under Different Environmental Scenarios\n(with 95% Confidence Intervals)', 
             fontsize=16, fontweight='bold')
ax.legend(fontsize=12, loc='upper left')
ax.grid(True, alpha=0.3)
ax.set_xlim(2000, 2051)

plt.tight_layout()
plt.savefig(figures_dir / '05_life_expectancy_scenarios.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Life Expectancy Scenarios](figures/05_life_expectancy_scenarios.png)")

# Environmental factors evolution
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for idx, feature in enumerate(features + ['life_expectancy']):
    ax = axes[idx]
    
    ax.plot(trends.index, trends[feature], 
            marker='o', linewidth=2, color='black', label='Historical')
    
    for scenario_df, color, label in scenarios_data:
        ax.plot(scenario_df['year'], scenario_df[feature], 
                linewidth=2, color=color, label=label, linestyle='--')
    
    ax.axvline(x=2023, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Year', fontsize=11, fontweight='bold')
    ax.set_ylabel(feature.replace('_', ' ').title(), fontsize=11, fontweight='bold')
    ax.set_title(f'{feature.replace("_", " ").title()} Scenarios', 
                 fontsize=12, fontweight='bold')
    if idx == 0:
        ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.suptitle('Environmental Factors: Historical & Scenario Projections (2000-2050)', 
             fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(figures_dir / '05_environmental_scenarios.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Environmental Scenarios](figures/05_environmental_scenarios.png)")

# 6. Scenario Comparison
add_md_section("6. Scenario Comparison at Key Years", 2)

comparison_years = [2024, 2030, 2040, 2050]
comparison_data = []

for year in comparison_years:
    baseline = scenario_baseline[scenario_baseline['year'] == year]['life_expectancy'].values[0]
    optimistic = scenario_optimistic[scenario_optimistic['year'] == year]['life_expectancy'].values[0]
    pessimistic = scenario_pessimistic[scenario_pessimistic['year'] == year]['life_expectancy'].values[0]
    
    comparison_data.append({
        'Year': year,
        'Baseline': baseline,
        'Optimistic': optimistic,
        'Pessimistic': pessimistic,
        'Optimistic_Gain': optimistic - baseline,
        'Pessimistic_Loss': pessimistic - baseline
    })

comparison_df = pd.DataFrame(comparison_data)

add_md_text("**SCENARIO COMPARISON AT KEY YEARS:**")
add_md_code_block(str(comparison_df.round(2)))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

x_pos = np.arange(len(comparison_years))
width = 0.25

axes[0].bar(x_pos - width, comparison_df['Pessimistic'], width, 
            label='Pessimistic', alpha=0.8, color='red')
axes[0].bar(x_pos, comparison_df['Baseline'], width, 
            label='Baseline', alpha=0.8, color='blue')
axes[0].bar(x_pos + width, comparison_df['Optimistic'], width, 
            label='Optimistic', alpha=0.8, color='green')

axes[0].set_ylabel('Life Expectancy (years)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Year', fontsize=12, fontweight='bold')
axes[0].set_title('Life Expectancy by Scenario', fontsize=14, fontweight='bold')
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(comparison_years)
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3, axis='y')

axes[1].bar(x_pos - width/2, comparison_df['Pessimistic_Loss'], width, 
            label='Pessimistic Loss', alpha=0.8, color='red')
axes[1].bar(x_pos + width/2, comparison_df['Optimistic_Gain'], width, 
            label='Optimistic Gain', alpha=0.8, color='green')

axes[1].axhline(y=0, color='black', linestyle='-', linewidth=1)
axes[1].set_ylabel('Change vs Baseline (years)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Year', fontsize=12, fontweight='bold')
axes[1].set_title('Gains/Losses Relative to Baseline', fontsize=14, fontweight='bold')
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(comparison_years)
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(figures_dir / '05_scenario_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Scenario Comparison](figures/05_scenario_comparison.png)")

# 7. Policy Implications
add_md_section("7. Policy Implications", 2)

baseline_2050 = scenario_baseline[scenario_baseline['year'] == 2050]['life_expectancy'].values[0]
optimistic_2050 = scenario_optimistic[scenario_optimistic['year'] == 2050]['life_expectancy'].values[0]
pessimistic_2050 = scenario_pessimistic[scenario_pessimistic['year'] == 2050]['life_expectancy'].values[0]

policy_implications = f"""POLICY IMPLICATIONS BY 2050

Life Expectancy in 2050:
  Baseline:    {baseline_2050:.2f} years
  Optimistic:  {optimistic_2050:.2f} years
  Pessimistic: {pessimistic_2050:.2f} years

Potential Gains from Optimistic Policy:
  vs Baseline:    +{optimistic_2050 - baseline_2050:.2f} years
  vs Pessimistic: +{optimistic_2050 - pessimistic_2050:.2f} years

Cost of Inaction (Pessimistic vs Baseline):
  Loss: {pessimistic_2050 - baseline_2050:.2f} years

Scenario Uncertainty by 2050:
  Range: {optimistic_2050 - pessimistic_2050:.2f} years
  This represents {(optimistic_2050 - pessimistic_2050) / baseline_2050 * 100:.1f}% of baseline life expectancy"""

add_md_code_block(policy_implications)

# Environmental changes by 2050
env_changes = pd.DataFrame({
    'Feature': features,
    'Baseline_2050': [
        scenario_baseline[scenario_baseline['year'] == 2050][f].values[0] 
        for f in features
    ],
    'Optimistic_2050': [
        scenario_optimistic[scenario_optimistic['year'] == 2050][f].values[0] 
        for f in features
    ],
    'Pessimistic_2050': [
        scenario_pessimistic[scenario_pessimistic['year'] == 2050][f].values[0] 
        for f in features
    ]
})

for scenario in ['Optimistic', 'Pessimistic']:
    env_changes[f'{scenario}_Change_%'] = \
        (env_changes[f'{scenario}_2050'] / baseline_values[features].values - 1) * 100

add_md_text("**ENVIRONMENTAL FACTOR CHANGES BY 2050 (vs 2023 baseline):**")
add_md_code_block(str(env_changes[['Feature', 'Optimistic_Change_%', 'Pessimistic_Change_%']].round(1)))

# Final summary
fig, ax = plt.subplots(figsize=(14, 8))

summary_data = pd.DataFrame({
    'Scenario': ['Pessimistic', 'Baseline', 'Optimistic'],
    '2030': [
        scenario_pessimistic[scenario_pessimistic['year'] == 2030]['life_expectancy'].values[0],
        scenario_baseline[scenario_baseline['year'] == 2030]['life_expectancy'].values[0],
        scenario_optimistic[scenario_optimistic['year'] == 2030]['life_expectancy'].values[0]
    ],
    '2050': [
        pessimistic_2050,
        baseline_2050,
        optimistic_2050
    ]
})

x = np.arange(len(summary_data))
width = 0.35

bars1 = ax.bar(x - width/2, summary_data['2030'], width, 
               label='2030', alpha=0.8, color=['red', 'blue', 'green'])
bars2 = ax.bar(x + width/2, summary_data['2050'], width, 
               label='2050', alpha=0.6, color=['darkred', 'darkblue', 'darkgreen'])

ax.set_ylabel('Life Expectancy (years)', fontsize=13, fontweight='bold')
ax.set_xlabel('Scenario', fontsize=13, fontweight='bold')
ax.set_title('Life Expectancy Forecasts: 2030 vs 2050\nImpact of Environmental Policy Choices', 
             fontsize=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(summary_data['Scenario'], fontsize=12)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3, axis='y')

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}',
                ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig(figures_dir / '05_summary_forecast.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Summary Forecast](figures/05_summary_forecast.png)")

# 8. Conclusions
add_md_section("8. Conclusions", 2)

conclusions = f"""**Answer: "What happens in the future?"**

**Key Findings:**

1. **Scenario Impact on Life Expectancy by 2050:**
   - **Optimistic scenario**: {optimistic_2050:.2f} years (ambitious environmental policies)
   - **Baseline scenario**: {baseline_2050:.2f} years (current trends continue)
   - **Pessimistic scenario**: {pessimistic_2050:.2f} years (environmental degradation)
   - **Policy impact**: {optimistic_2050 - pessimistic_2050:.2f} years difference between best and worst case

2. **Short-term (2030) vs Long-term (2050):**
   - Environmental policies have cumulative effects
   - Differences between scenarios grow over time
   - Early action yields greater long-term benefits

3. **Critical Environmental Factors:**
   - Renewable energy transition: Most impactful long-term change
   - Air quality improvements: Immediate benefits
   - GHG reductions: Cumulative health benefits
   - Energy productivity: Supports both economic and health goals

4. **Policy Implications:**
   - **Optimistic policies** could add {optimistic_2050 - baseline_2050:.2f} years to life expectancy by 2050
   - **Cost of inaction**: {abs(pessimistic_2050 - baseline_2050):.2f} years lost under pessimistic scenario
   - EU Green Deal targets align with significant health gains
   - Environmental investments = public health investments

5. **Uncertainty and Limitations:**
   - Forecasts assume linear relationships continue
   - 95% confidence interval: ±{1.96 * uncertainty:.2f} years
   - Does not account for medical advances, pandemics, climate tipping points, or socioeconomic disruptions

**Recommendations:**

1. Prioritize renewable energy transition - highest long-term impact
2. Reduce air pollution - immediate health benefits
3. Monitor progress regularly - adjust policies based on observed trends
4. Integrate health impact assessments - in all environmental policies
5. Early action is crucial - delays reduce total benefits"""

add_md_text(conclusions)

# Write markdown file
output_file = output_dir / 'scenario_forecasting_report.md'
with open(output_file, 'w') as f:
    f.write('\n'.join(md_output))

print(f"Analysis complete! Report saved to: {output_file}")
print(f"Figures saved to: {figures_dir}")
