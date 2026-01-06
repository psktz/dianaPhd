
# Random Forest: Non-Linear Feature Importance Analysis

**Research Question**: Which factors matter the most, even in a non-linear way?

**Method**: Random Forest Regression with feature importance ranking, permutation importance, partial dependence plots, and SHAP values


## 1. Load Data


```
Complete observations: 363
Countries: 28
```

**Feature distributions:**


```
         pm10    pm25  renewable_share  energy_productivity  ghg_emissions
count  363.00  363.00           363.00               363.00          363.0
mean    23.99   15.39            22.56                 6.74            9.7
std      8.65    7.02            17.14                 3.12            6.7
min      8.60    4.60             1.92                 1.66           -0.4
25%     18.30   10.35            10.34                 4.48            6.3
50%     23.30   14.40            17.02                 6.69            8.6
75%     28.95   19.30            29.52                 8.43           11.4
max     60.40   51.40            78.61                19.65           42.3
```


## 2. Train Random Forest Model


```
Training set: 290 observations
Test set: 73 observations
```


```
MODEL PERFORMANCE

Training Set:
  MAE: 0.385 years
  RMSE: 0.538 years
  R²: 0.9620

Test Set:
  MAE: 0.615 years
  RMSE: 0.860 years
  R²: 0.9075

Out-of-Bag Score: 0.9162
```

**5-Fold CV R² Score**: 0.5863 (+/- 0.3933)


## 3. Feature Importance Analysis

**Feature Importance (Mean Decrease in Impurity):**


```
               Feature  Importance
3  energy_productivity    0.690954
4        ghg_emissions    0.167786
2      renewable_share    0.105753
0                 pm10    0.024076
1                 pm25    0.011431
```

![Feature Importance](figures/02_feature_importance.png)


## 4. Permutation Importance

**Permutation Importance:**


```
               Feature  Importance       Std
3  energy_productivity    1.433730  0.218451
4        ghg_emissions    0.267153  0.055709
2      renewable_share    0.095345  0.025542
0                 pm10    0.014413  0.004187
1                 pm25    0.001755  0.003062
```

![Permutation Importance](figures/02_permutation_importance.png)


## 5. Partial Dependence Plots

![Partial Dependence](figures/02_partial_dependence.png)


## 6. SHAP Values for Model Interpretability

![SHAP Summary](figures/02_shap_summary.png)

![SHAP Bar](figures/02_shap_bar.png)


## 7. Prediction vs Actual

![Predictions vs Actual](figures/02_predictions_vs_actual.png)


## 8. Conclusions

**Answer: "Which factors matter the most, even in a non-linear way?"**

Based on Random Forest analysis:

**Most Important Features** (ranked by importance):
1. energy_productivity: 0.6910
2. ghg_emissions: 0.1678
3. renewable_share: 0.1058

**Key Insights**:
- **Non-linear relationships**: Partial dependence plots reveal non-linear effects
- **Feature interactions**: Random Forest captures complex interactions automatically
- **Model performance**: Test R² = 0.9075 indicates good predictive power
- **SHAP values**: Show both magnitude and direction of each feature's impact

**Interpretation**:
- Unlike linear models, Random Forest captures threshold effects and interactions
- Some features may have diminishing returns or non-monotonic relationships
- Results complement panel regression by revealing non-linear patterns
