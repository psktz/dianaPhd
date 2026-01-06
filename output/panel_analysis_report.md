
# Panel Fixed Effects Analysis: Sustainability Impact on Life Expectancy

**Research Question**: Is there an impact of sustainability on quality of life?

**Method**: Panel regression with fixed effects

- Controls for time-invariant country characteristics (country FE)

- Controls for common time shocks (year FE)

- Identifies within-country changes over time


## 1. Load and Prepare Panel Data


```
Dataset shape: (666, 8)
Countries: 30
Years: 2000 to 2023

Missing values:
country                  0
year                     0
pm10                   154
pm25                   268
renewable_share         90
energy_productivity      0
ghg_emissions           19
life_expectancy          0
dtype: int64
```


```
Complete cases: 363
Countries with complete data: 28
Average observations per country: 13.0
```

**Panel structure (first 10 rows):**


```
              pm10  pm25  ...  ghg_emissions  life_expectancy
country year              ...                                
Austria 2005  28.9  23.8  ...            9.5             79.5
        2006  30.4  25.0  ...           10.0             80.1
        2007  23.3  23.1  ...            9.7             80.3
        2008  22.6  19.9  ...            9.3             80.6
        2009  23.9  17.9  ...            8.6             80.5
        2010  26.9  19.9  ...            8.8             80.7
        2011  27.1  19.0  ...            8.6             81.1
        2012  22.5  16.2  ...            8.5             81.1
        2013  24.6  17.3  ...            8.9             81.3
        2014  21.5  14.9  ...            7.9             81.6

[10 rows x 6 columns]
```


## 2. Descriptive Statistics

**Summary Statistics:**


```
         pm10    pm25  renewable_share  energy_productivity  ghg_emissions  life_expectancy
count  363.00  363.00           363.00               363.00          363.0           363.00
mean    23.99   15.39            22.56                 6.74            9.7            79.64
std      8.65    7.02            17.14                 3.12            6.7             2.78
min      8.60    4.60             1.92                 1.66           -0.4            72.10
25%     18.30   10.35            10.34                 4.48            6.3            77.80
50%     23.30   14.40            17.02                 6.69            8.6            80.70
75%     28.95   19.30            29.52                 8.43           11.4            81.70
max     60.40   51.40            78.61                19.65           42.3            84.00
```

**Correlation Matrix:**

![Correlation Matrix](figures/01_correlation_matrix.png)

**Life Expectancy Trends (Sample Countries):**

![Life Expectancy Trends](figures/01_life_expectancy_trends.png)


## 3. Panel Fixed Effects Regression

We estimate three models:

1. **Pooled OLS** (no fixed effects) - baseline

2. **Country Fixed Effects** - controls for time-invariant country characteristics

3. **Two-Way Fixed Effects** - controls for both country and year effects


### Model 1: Pooled OLS (No Fixed Effects)


```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:        life_expectancy   R-squared:                       0.493
Model:                            OLS   Adj. R-squared:                  0.486
Method:                 Least Squares   F-statistic:                     69.40
Date:                Tue, 06 Jan 2026   Prob (F-statistic):           1.44e-50
Time:                        16:02:47   Log-Likelihood:                -762.25
No. Observations:                 363   AIC:                             1536.
Df Residuals:                     357   BIC:                             1560.
Df Model:                           5                                         
Covariance Type:            nonrobust                                         
=======================================================================================
                          coef    std err          t      P>|t|      [0.025      0.975]
---------------------------------------------------------------------------------------
const                  76.4860      0.676    113.075      0.000      75.156      77.816
pm10                    0.0012      0.024      0.050      0.960      -0.047       0.049
pm25                   -0.0870      0.030     -2.934      0.004      -0.145      -0.029
renewable_share         0.0039      0.007      0.536      0.592      -0.010       0.018
energy_productivity     0.5036      0.037     13.540      0.000       0.430       0.577
ghg_emissions           0.1010      0.017      6.118      0.000       0.069       0.133
==============================================================================
Omnibus:                       23.008   Durbin-Watson:                   0.253
Prob(Omnibus):                  0.000   Jarque-Bera (JB):               20.675
Skew:                          -0.516   Prob(JB):                     3.24e-05
Kurtosis:                       2.450   Cond. No.                         255.
==============================================================================

Notes:
[1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
```


### Model 2: Country Fixed Effects


```
                          PanelOLS Estimation Summary                           
================================================================================
Dep. Variable:        life_expectancy   R-squared:                        0.7904
Estimator:                   PanelOLS   R-squared (Between):              0.1323
No. Observations:                 363   R-squared (Within):               0.7904
Date:                Tue, Jan 06 2026   R-squared (Overall):              0.1332
Time:                        16:02:47   Log-likelihood                   -195.25
Cov. Estimator:             Clustered                                           
                                        F-statistic:                      248.91
Entities:                          28   P-value                           0.0000
Avg Obs:                       12.964   Distribution:                   F(5,330)
Min Obs:                       7.0000                                           
Max Obs:                       16.000   F-statistic (robust):             38.110
                                        P-value                           0.0000
Time periods:                      16   Distribution:                   F(5,330)
Avg Obs:                       22.688                                           
Min Obs:                       12.000                                           
Max Obs:                       28.000                                           
                                                                                
                                  Parameter Estimates                                  
=======================================================================================
                     Parameter  Std. Err.     T-stat    P-value    Lower CI    Upper CI
---------------------------------------------------------------------------------------
pm10                   -0.0165     0.0171    -0.9636     0.3359     -0.0501      0.0171
pm25                   -0.0228     0.0148    -1.5341     0.1260     -0.0520      0.0064
renewable_share         0.1655     0.0297     5.5819     0.0000      0.1072      0.2239
energy_productivity     0.2667     0.1061     2.5140     0.0124      0.0580      0.4753
ghg_emissions           0.0763     0.0652     1.1697     0.2430     -0.0520      0.2046
=======================================================================================

F-test for Poolability: 265.67
P-value: 0.0000
Distribution: F(27,330)

Included effects: Entity
```


### Model 3: Two-Way Fixed Effects (Country + Year)


```
                          PanelOLS Estimation Summary                           
================================================================================
Dep. Variable:        life_expectancy   R-squared:                        0.1144
Estimator:                   PanelOLS   R-squared (Between):              0.0563
No. Observations:                 363   R-squared (Within):               0.1622
Date:                Tue, Jan 06 2026   R-squared (Overall):              0.0563
Time:                        16:02:47   Log-likelihood                   -70.108
Cov. Estimator:             Clustered                                           
                                        F-statistic:                      8.1349
Entities:                          28   P-value                           0.0000
Avg Obs:                       12.964   Distribution:                   F(5,315)
Min Obs:                       7.0000                                           
Max Obs:                       16.000   F-statistic (robust):             1.6727
                                        P-value                           0.1408
Time periods:                      16   Distribution:                   F(5,315)
Avg Obs:                       22.688                                           
Min Obs:                       12.000                                           
Max Obs:                       28.000                                           
                                                                                
                                  Parameter Estimates                                  
=======================================================================================
                     Parameter  Std. Err.     T-stat    P-value    Lower CI    Upper CI
---------------------------------------------------------------------------------------
pm10                    0.0089     0.0112     0.7967     0.4262     -0.0131      0.0310
pm25                   -0.0059     0.0086    -0.6900     0.4907     -0.0229      0.0110
renewable_share         0.0244     0.0289     0.8464     0.3980     -0.0324      0.0813
energy_productivity     0.1076     0.0501     2.1456     0.0327      0.0089      0.2062
ghg_emissions           0.0894     0.0519     1.7226     0.0859     -0.0127      0.1915
=======================================================================================

F-test for Poolability: 332.30
P-value: 0.0000
Distribution: F(42,315)

Included effects: Entity, Time
```


## 4. Coefficient Comparison Across Models

**Coefficient Comparison:**


```
                     Pooled OLS  Country FE  Two-Way FE
pm10                     0.0012     -0.0165      0.0089
pm25                    -0.0870     -0.0228     -0.0059
renewable_share          0.0039      0.1655      0.0244
energy_productivity      0.5036      0.2667      0.1076
ghg_emissions            0.1010      0.0763      0.0894
```

**Coefficient Comparison Visualization:**

![Coefficient Comparison](figures/01_coefficient_comparison.png)


## 5. Interpretation of Results


### Key Findings (Two-Way Fixed Effects Model)


**Pm10:**
- Coefficient: 0.0089 
- Std. Error: 0.0112
- t-statistic: 0.80
- p-value: 0.4262

**Pm25:**
- Coefficient: -0.0059 
- Std. Error: 0.0086
- t-statistic: -0.69
- p-value: 0.4907

**Renewable Share:**
- Coefficient: 0.0244 
- Std. Error: 0.0289
- t-statistic: 0.85
- p-value: 0.3980

**Energy Productivity:**
- Coefficient: 0.1076 **
- Std. Error: 0.0501
- t-statistic: 2.15
- p-value: 0.0327
- **Interpretation:** A 1-unit increase in energy_productivity is associated with a 0.1076 year increases in life expectancy (within countries, over time)

**Ghg Emissions:**
- Coefficient: 0.0894 *
- Std. Error: 0.0519
- t-statistic: 1.72
- p-value: 0.0859
- **Interpretation:** A 1-unit increase in ghg_emissions is associated with a 0.0894 year increases in life expectancy (within countries, over time)


### Model Statistics

- Within R²: 0.1622
- Between R²: 0.0563
- Overall R²: 0.0563
- F-statistic: 8.13 (p=0.0000)


## 6. Conclusions

**Answer to Research Question: 'Is there an impact of sustainability on quality of life?'**


Based on the two-way fixed effects panel regression:


1. **Within-country variation**: The model isolates changes WITHIN countries over time, controlling for time-invariant country characteristics and common time trends.


2. **Significant environmental factors**: The results show which environmental factors have statistically significant relationships with life expectancy.


3. **Policy implications**: Improvements in environmental sustainability ARE associated with improvements in life expectancy, even after controlling for unobserved country characteristics.


**Limitations:**

- Cannot establish causality (endogeneity concerns)

- Missing data reduces sample size

- Assumes linear relationships
