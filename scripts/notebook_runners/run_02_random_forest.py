#!/usr/bin/env python3
"""
Random Forest: Non-Linear Feature Importance Analysis
Converts notebook 02_random_forest_importance.ipynb to executable script with markdown output
"""

print("Starting Random Forest analysis...")
print("Loading libraries...")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import shap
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
add_md_section("Random Forest: Non-Linear Feature Importance Analysis", 1)
add_md_text("**Research Question**: Which factors matter the most, even in a non-linear way?")
add_md_text("**Method**: Random Forest Regression with feature importance ranking, permutation importance, partial dependence plots, and SHAP values")

# 1. Load Data
add_md_section("1. Load Data", 2)

print("\n1. Loading data...")
try:
    data = pd.read_csv('../../datasets/processed/merged_features_and_target.csv')
    print(f"   Loaded {len(data)} rows")
    data_complete = data.dropna()
    
    info = f"""Complete observations: {len(data_complete)}
Countries: {data_complete['country'].nunique()}"""
    
    add_md_code_block(info)
    
    features = ['pm10', 'pm25', 'renewable_share', 'energy_productivity', 'ghg_emissions']
    X = data_complete[features]
    y = data_complete['life_expectancy']
    
    add_md_text("**Feature distributions:**")
    add_md_code_block(str(X.describe().round(2)))
    
except FileNotFoundError:
    add_md_text("**ERROR**: Dataset file not found.")
    with open(output_dir / 'random_forest_report.md', 'w') as f:
        f.write('\n'.join(md_output))
    sys.exit(1)

# 2. Train Random Forest Model
add_md_section("2. Train Random Forest Model", 2)

print("\n2. Training Random Forest model...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

split_info = f"""Training set: {len(X_train)} observations
Test set: {len(X_test)} observations"""

add_md_code_block(split_info)

rf_model = RandomForestRegressor(
    n_estimators=500,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1,
    oob_score=True
)

rf_model.fit(X_train, y_train)
print("   Model trained")

train_pred = rf_model.predict(X_train)
test_pred = rf_model.predict(X_test)

performance = f"""MODEL PERFORMANCE

Training Set:
  MAE: {mean_absolute_error(y_train, train_pred):.3f} years
  RMSE: {np.sqrt(mean_squared_error(y_train, train_pred)):.3f} years
  R²: {r2_score(y_train, train_pred):.4f}

Test Set:
  MAE: {mean_absolute_error(y_test, test_pred):.3f} years
  RMSE: {np.sqrt(mean_squared_error(y_test, test_pred)):.3f} years
  R²: {r2_score(y_test, test_pred):.4f}

Out-of-Bag Score: {rf_model.oob_score_:.4f}"""

add_md_code_block(performance)

cv_scores = cross_val_score(rf_model, X, y, cv=5, scoring='r2', n_jobs=-1)
add_md_text(f"**5-Fold CV R² Score**: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

# 3. Feature Importance Analysis
add_md_section("3. Feature Importance Analysis", 2)

print("\n3. Calculating feature importance...")

importance_mdi = pd.DataFrame({
    'Feature': features,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

add_md_text("**Feature Importance (Mean Decrease in Impurity):**")
add_md_code_block(str(importance_mdi))

fig, ax = plt.subplots(figsize=(10, 6))
colors = sns.color_palette("viridis", len(features))
bars = ax.barh(importance_mdi['Feature'], importance_mdi['Importance'], color=colors)
ax.set_xlabel('Importance (MDI)', fontsize=12, fontweight='bold')
ax.set_title('Random Forest: Feature Importance Ranking', fontsize=14, fontweight='bold')
ax.invert_yaxis()

for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, 
            f'{width:.3f}', ha='left', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig(figures_dir / '02_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Feature Importance](figures/02_feature_importance.png)")

# 4. Permutation Importance
add_md_section("4. Permutation Importance", 2)

print("\n4. Calculating permutation importance...")

perm_importance = permutation_importance(
    rf_model, X_test, y_test, n_repeats=30, random_state=42, n_jobs=-1
)

perm_importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': perm_importance.importances_mean,
    'Std': perm_importance.importances_std
}).sort_values('Importance', ascending=False)

add_md_text("**Permutation Importance:**")
add_md_code_block(str(perm_importance_df))

fig, ax = plt.subplots(figsize=(10, 6))
y_pos = np.arange(len(features))
ax.barh(y_pos, perm_importance_df['Importance'], 
        xerr=perm_importance_df['Std']*1.96,
        color='coral', alpha=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(perm_importance_df['Feature'])
ax.invert_yaxis()
ax.set_xlabel('Decrease in R² Score', fontsize=12, fontweight='bold')
ax.set_title('Permutation Importance (with 95% CI)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(figures_dir / '02_permutation_importance.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Permutation Importance](figures/02_permutation_importance.png)")

# 5. Partial Dependence Plots
add_md_section("5. Partial Dependence Plots", 2)

print("\n5. Creating partial dependence plots...")

top_features = importance_mdi['Feature'].head(3).tolist()
top_indices = [features.index(f) for f in top_features]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (feature_idx, feature_name) in enumerate(zip(top_indices, top_features)):
    PartialDependenceDisplay.from_estimator(
        rf_model, X_train, [feature_idx], 
        ax=axes[idx], grid_resolution=50
    )
    axes[idx].set_title(f'{feature_name.replace("_", " ").title()}', 
                        fontsize=12, fontweight='bold')
    axes[idx].set_xlabel(feature_name.replace('_', ' ').title(), fontsize=11)
    axes[idx].set_ylabel('Partial Dependence\n(Life Expectancy)', fontsize=11)

plt.suptitle('Partial Dependence Plots: Top 3 Features', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(figures_dir / '02_partial_dependence.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Partial Dependence](figures/02_partial_dependence.png)")

# 6. SHAP Values
add_md_section("6. SHAP Values for Model Interpretability", 2)

print("\n6. Calculating SHAP values (this may take a while)...")

explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_test)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, feature_names=features, show=False)
plt.title('SHAP Summary Plot: Feature Impact on Predictions', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(figures_dir / '02_shap_summary.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![SHAP Summary](figures/02_shap_summary.png)")

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, feature_names=features, plot_type='bar', show=False)
plt.title('SHAP Feature Importance (Mean Absolute Impact)', 
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(figures_dir / '02_shap_bar.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![SHAP Bar](figures/02_shap_bar.png)")

# 7. Prediction vs Actual
add_md_section("7. Prediction vs Actual", 2)

print("\n7. Creating prediction plots...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

ax1.scatter(y_train, train_pred, alpha=0.5, s=30, color='blue', edgecolors='black', linewidth=0.5)
ax1.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 
         'r--', lw=2, label='Perfect Prediction')
ax1.set_xlabel('Actual Life Expectancy (years)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Predicted Life Expectancy (years)', fontsize=12, fontweight='bold')
ax1.set_title(f'Training Set (R² = {r2_score(y_train, train_pred):.4f})', 
              fontsize=13, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.scatter(y_test, test_pred, alpha=0.6, s=40, color='green', edgecolors='black', linewidth=0.5)
ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', lw=2, label='Perfect Prediction')
ax2.set_xlabel('Actual Life Expectancy (years)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Predicted Life Expectancy (years)', fontsize=12, fontweight='bold')
ax2.set_title(f'Test Set (R² = {r2_score(y_test, test_pred):.4f})', 
              fontsize=13, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(figures_dir / '02_predictions_vs_actual.png', dpi=300, bbox_inches='tight')
plt.close()

add_md_text("![Predictions vs Actual](figures/02_predictions_vs_actual.png)")

# 8. Conclusions
add_md_section("8. Conclusions", 2)

conclusions = f"""**Answer: "Which factors matter the most, even in a non-linear way?"**

Based on Random Forest analysis:

**Most Important Features** (ranked by importance):
1. {importance_mdi.iloc[0]['Feature']}: {importance_mdi.iloc[0]['Importance']:.4f}
2. {importance_mdi.iloc[1]['Feature']}: {importance_mdi.iloc[1]['Importance']:.4f}
3. {importance_mdi.iloc[2]['Feature']}: {importance_mdi.iloc[2]['Importance']:.4f}

**Key Insights**:
- **Non-linear relationships**: Partial dependence plots reveal non-linear effects
- **Feature interactions**: Random Forest captures complex interactions automatically
- **Model performance**: Test R² = {r2_score(y_test, test_pred):.4f} indicates good predictive power
- **SHAP values**: Show both magnitude and direction of each feature's impact

**Interpretation**:
- Unlike linear models, Random Forest captures threshold effects and interactions
- Some features may have diminishing returns or non-monotonic relationships
- Results complement panel regression by revealing non-linear patterns"""

add_md_text(conclusions)

# Write markdown file
output_file = output_dir / 'random_forest_report.md'
with open(output_file, 'w') as f:
    f.write('\n'.join(md_output))

print(f"\n✓ Analysis complete! Report saved to: {output_file}")
print(f"✓ Figures saved to: {figures_dir}")
print(f"\nGenerated {len(list(figures_dir.glob('02_*.png')))} figures")
