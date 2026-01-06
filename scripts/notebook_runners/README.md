# Notebook Analysis Runners

This directory contains Python scripts that convert the Jupyter notebooks to executable scripts with markdown report output.

## Scripts

### Individual Analysis Scripts

1. **`run_01_panel_analysis.py`** - Panel Fixed Effects Analysis
   - Research question: "Is there an impact of sustainability on quality of life?"
   - Output: `../output/panel_analysis_report.md`

2. **`run_02_random_forest.py`** - Random Forest Feature Importance
   - Research question: "Which factors matter the most, even in a non-linear way?"
   - Output: `../output/random_forest_report.md`

3. **`run_03_dynamic_panel.py`** - Dynamic Panel with Lagged Effects
   - Research question: "Are there lagged effects and inertia?"
   - Output: `../output/dynamic_panel_report.md`

4. **`run_04_gradient_boosting.py`** - Gradient Boosting Prediction
   - Research question: "How well can I predict?"
   - Output: `../output/gradient_boosting_report.md`

5. **`run_05_scenario_forecasting.py`** - Scenario Forecasting
   - Research question: "What happens in the future?"
   - Output: `../output/scenario_forecasting_report.md`

### Run All Analyses

**`run_all_analyses.sh`** - Bash script to run all analyses sequentially

## Usage

### Run individual analysis:

```bash
cd /home/psktz/projects/dianaPhd/scripts/notebook_runners
python run_01_panel_analysis.py
```

### Run all analyses:

```bash
cd /home/psktz/projects/dianaPhd/scripts/notebook_runners
./run_all_analyses.sh
```

Or from the project root:

```bash
bash scripts/notebook_runners/run_all_analyses.sh
```

## Output

All analyses generate:
- **Markdown reports** in `../output/`
- **Figures** (PNG files) in `../output/figures/`

## Requirements

Ensure all dependencies are installed:

```bash
pip install -r requirements.txt
```

Required packages:
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- xgboost, lightgbm
- linearmodels
- statsmodels
- shap

## Data Requirements

The scripts expect the merged dataset at:
```
../datasets/processed/merged_features_and_target.csv
```

Run the data processing scripts first if the dataset doesn't exist.

## Notes

- Scripts are designed to be run from the `notebook_runners` directory
- All paths are relative to the script location
- Figures directory is created automatically if it doesn't exist
- Each script is self-contained and can be run independently
