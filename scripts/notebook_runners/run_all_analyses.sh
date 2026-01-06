#!/bin/bash
# Run all analysis scripts and generate markdown reports

echo "=========================================="
echo "Running All Notebook Analyses"
echo "=========================================="
echo ""

# Change to notebook_runners directory
cd "$(dirname "$0")"

# Detect python command (use venv if available)
if command -v python &> /dev/null; then
    PYTHON_CMD=python
elif command -v python3 &> /dev/null; then
    PYTHON_CMD=python3
else
    echo "ERROR: Python not found"
    exit 1
fi

echo "Using: $PYTHON_CMD"
echo ""

echo "[1/5] Running Panel Fixed Effects Analysis..."
$PYTHON_CMD run_01_panel_analysis.py
if [ $? -ne 0 ]; then
    echo "ERROR: Panel analysis failed"
    exit 1
fi
echo "✓ Panel analysis complete"
echo ""

echo "[2/5] Running Random Forest Importance Analysis..."
$PYTHON_CMD run_02_random_forest.py
if [ $? -ne 0 ]; then
    echo "ERROR: Random Forest analysis failed"
    exit 1
fi
echo "✓ Random Forest analysis complete"
echo ""

echo "[3/5] Running Dynamic Panel Analysis..."
$PYTHON_CMD run_03_dynamic_panel.py
if [ $? -ne 0 ]; then
    echo "ERROR: Dynamic Panel analysis failed"
    exit 1
fi
echo "✓ Dynamic Panel analysis complete"
echo ""

echo "[4/5] Running Gradient Boosting Prediction..."
$PYTHON_CMD run_04_gradient_boosting.py
if [ $? -ne 0 ]; then
    echo "ERROR: Gradient Boosting analysis failed"
    exit 1
fi
echo "✓ Gradient Boosting analysis complete"
echo ""

echo "[5/5] Running Scenario Forecasting..."
$PYTHON_CMD run_05_scenario_forecasting.py
if [ $? -ne 0 ]; then
    echo "ERROR: Scenario Forecasting analysis failed"
    exit 1
fi
echo "✓ Scenario Forecasting analysis complete"
echo ""

echo "=========================================="
echo "All analyses complete!"
echo "=========================================="
echo ""
echo "Reports saved to: ../../output/"
echo "Figures saved to: ../../output/figures/"
echo ""
echo "Generated reports:"
echo "  - panel_analysis_report.md"
echo "  - random_forest_report.md"
echo "  - dynamic_panel_report.md"
echo "  - gradient_boosting_report.md"
echo "  - scenario_forecasting_report.md"
