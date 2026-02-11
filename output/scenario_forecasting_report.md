
# Scenario Forecasting: Future Life Expectancy Under Different Environmental Policies

**Research Question**: What happens in the future?

**Method**: Time series forecasting + scenario analysis with three policy scenarios (Baseline, Optimistic, Pessimistic)


## 1. Load Data and Historical Trend Analysis


```
Historical data: 363 observations
Countries: 28
Years: 2004 - 2019
```

**Historical Trends (mean across all countries):**


```
        pm10   pm25  renewable_share  energy_productivity  ghg_emissions  life_expectancy
count  16.00  16.00            16.00                16.00          16.00            16.00
mean   24.56  15.76            22.02                 6.67           9.86            79.53
std     3.00   2.35             3.14                 0.51           1.11             0.62
min    19.76  11.71            15.52                 6.06           8.12            78.65
25%    22.15  14.05            20.55                 6.31           9.41            79.02
50%    24.23  15.90            21.95                 6.37           9.53            79.60
75%    26.62  17.30            24.87                 7.17          10.07            80.00
max    30.85  20.50            26.80                 7.67          12.59            80.58
```

![Historical Trends](figures/05_historical_trends.png)


```
Average Annual Growth Rates (%):
  pm10: -1.55%
  pm25: -1.56%
  renewable_share: 1.86%
  energy_productivity: 1.16%
  ghg_emissions: -1.76%
  life_expectancy: 0.10%

```


## 2. Train Predictive Model


```
Model Performance:
  Test R²: 0.9332
  Test MAE: 0.538 years
```


## 3. Define Future Scenarios (2024-2050)


```
Baseline Values (2021-2023 average):
  pm10: 20.97
  pm25: 12.88
  renewable_share: 25.88
  energy_productivity: 7.41
  ghg_emissions: 9.35

```

**Scenarios:**

- **Baseline**: Current trends continue (linear extrapolation)
- **Optimistic** (EU Green Deal targets): Renewable 80%, PM -70%, GHG -90% by 2050
- **Pessimistic**: Environmental degradation continues


Scenarios created for years 2024-2050


## 4. Generate Forecasts


```
Forecasts generated with 95% confidence intervals
Uncertainty (1.96 * MAE): ±1.06 years
```


```
LIFE EXPECTANCY FORECASTS (Key Years)

2024:
  Baseline:    80.89 years
  Optimistic:  81.14 years (+0.25)
  Pessimistic: 80.65 years (-0.24)
  Range:       0.49 years

2030:
  Baseline:    81.42 years
  Optimistic:  81.73 years (+0.31)
  Pessimistic: 80.92 years (-0.50)
  Range:       0.81 years

2040:
  Baseline:    81.98 years
  Optimistic:  82.62 years (+0.64)
  Pessimistic: 80.31 years (-1.67)
  Range:       2.31 years

2050:
  Baseline:    82.15 years
  Optimistic:  82.48 years (+0.33)
  Pessimistic: 79.61 years (-2.54)
  Range:       2.87 years


```


## 5. Visualize Scenarios

![Life Expectancy Scenarios](figures/05_life_expectancy_scenarios.png)

![Environmental Scenarios](figures/05_environmental_scenarios.png)


## 6. Scenario Comparison at Key Years

**SCENARIO COMPARISON AT KEY YEARS:**


```
   Year   Baseline  Optimistic  Pessimistic  Optimistic_Gain  Pessimistic_Loss
0  2024  80.889999   81.139999    80.650002             0.25             -0.24
1  2030  81.419998   81.730003    80.919998             0.31             -0.50
2  2040  81.980003   82.620003    80.309998             0.64             -1.67
3  2050  82.150002   82.480003    79.610001             0.33             -2.54
```

![Scenario Comparison](figures/05_scenario_comparison.png)


## 7. Policy Implications


```
POLICY IMPLICATIONS BY 2050

Life Expectancy in 2050:
  Baseline:    82.15 years
  Optimistic:  82.48 years
  Pessimistic: 79.61 years

Potential Gains from Optimistic Policy:
  vs Baseline:    +0.33 years
  vs Pessimistic: +2.87 years

Cost of Inaction (Pessimistic vs Baseline):
  Loss: -2.54 years

Scenario Uncertainty by 2050:
  Range: 2.87 years
  This represents 3.5% of baseline life expectancy
```

**ENVIRONMENTAL FACTOR CHANGES BY 2050 (vs 2023 baseline):**


```
               Feature  Optimistic_Change_%  Pessimistic_Change_%
0                 pm10                -67.5                  27.0
1                 pm25                -67.5                  27.0
2      renewable_share                154.9                  -2.5
3  energy_productivity                122.1                  14.4
4        ghg_emissions                -94.5                  27.0
```

![Summary Forecast](figures/05_summary_forecast.png)


## 8. Conclusions

**Answer: "What happens in the future?"**

**Key Findings:**

1. **Scenario Impact on Life Expectancy by 2050:**
   - **Optimistic scenario**: 82.48 years (ambitious environmental policies)
   - **Baseline scenario**: 82.15 years (current trends continue)
   - **Pessimistic scenario**: 79.61 years (environmental degradation)
   - **Policy impact**: 2.87 years difference between best and worst case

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
   - **Optimistic policies** could add 0.33 years to life expectancy by 2050
   - **Cost of inaction**: 2.54 years lost under pessimistic scenario
   - EU Green Deal targets align with significant health gains
   - Environmental investments = public health investments

5. **Uncertainty and Limitations:**
   - Forecasts assume linear relationships continue
   - 95% confidence interval: ±1.06 years
   - Does not account for medical advances, pandemics, climate tipping points, or socioeconomic disruptions

**Recommendations:**

1. Prioritize renewable energy transition - highest long-term impact
2. Reduce air pollution - immediate health benefits
3. Monitor progress regularly - adjust policies based on observed trends
4. Integrate health impact assessments - in all environmental policies
5. Early action is crucial - delays reduce total benefits
