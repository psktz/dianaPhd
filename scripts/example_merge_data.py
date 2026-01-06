#!/usr/bin/env python3
"""
Example script: Merge all processed features with life expectancy target variable.

This demonstrates how to combine all the processed environmental datasets
into a single DataFrame ready for machine learning.

Usage:
    python scripts/example_merge_data.py
"""

import sys
from pathlib import Path
import pandas as pd

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))


def merge_all_features():
    """
    Merge all processed environmental features with life expectancy.

    Returns:
        DataFrame with all features and target variable
    """
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'datasets' / 'processed' / 'country'

    print("=" * 80)
    print(" MERGING ENVIRONMENTAL FEATURES WITH LIFE EXPECTANCY")
    print("=" * 80)

    # Load all datasets
    print("\n1. Loading datasets...")
    air_quality = pd.read_csv(data_dir / 'air_quality.csv')
    renewable = pd.read_csv(data_dir / 'renewable_energy_share.csv')
    energy_prod = pd.read_csv(data_dir / 'energy_productivity.csv')
    ghg = pd.read_csv(data_dir / 'greenhouse_gas_emissions.csv')
    life_exp = pd.read_csv(data_dir / 'life_expectancy_at_birth.csv')

    print(f"   ✓ Air quality: {len(air_quality)} rows")
    print(f"   ✓ Renewable energy: {len(renewable)} rows")
    print(f"   ✓ Energy productivity: {len(energy_prod)} rows")
    print(f"   ✓ Greenhouse gas: {len(ghg)} rows")
    print(f"   ✓ Life expectancy: {len(life_exp)} rows")

    # Pivot air quality to have PM10 and PM2.5 as separate columns
    print("\n2. Pivoting air quality data (PM10 and PM2.5)...")
    air_pivot = air_quality.pivot_table(
        index=['country', 'year'],
        columns='particle_type',
        values='value'
    ).reset_index()
    air_pivot.columns.name = None
    print(f"   ✓ Air quality pivoted: {len(air_pivot)} rows")

    # Filter GHG to get only absolute values from Sheet 1
    print("\n3. Filtering greenhouse gas data (absolute values only)...")
    ghg_filtered = ghg[(ghg['metric_type'] == 'absolute') & (ghg['sheet_name'] == 'Sheet 1')]
    print(f"   ✓ GHG filtered: {len(ghg_filtered)} rows")

    # Merge all features
    print("\n4. Merging all features...")
    features = air_pivot.copy()

    features = features.merge(
        renewable[['country', 'year', 'value']],
        on=['country', 'year'],
        how='outer',
        suffixes=('', '_renewable')
    )

    features = features.merge(
        energy_prod[['country', 'year', 'value']],
        on=['country', 'year'],
        how='outer',
        suffixes=('', '_energy')
    )

    features = features.merge(
        ghg_filtered[['country', 'year', 'value']],
        on=['country', 'year'],
        how='outer',
        suffixes=('', '_ghg')
    )

    # Rename columns for clarity
    features.rename(columns={
        'PM10': 'pm10',
        'PM2.5': 'pm25',
        'value': 'renewable_share',
        'value_energy': 'energy_productivity',
        'value_ghg': 'ghg_emissions'
    }, inplace=True)

    print(f"   ✓ Features merged: {len(features)} rows, {len(features.columns)} columns")

    # Merge with target variable (inner join to keep only complete cases)
    print("\n5. Merging with life expectancy (target variable)...")
    data = features.merge(
        life_exp[['country', 'year', 'value']],
        on=['country', 'year'],
        how='inner'
    )
    data.rename(columns={'value': 'life_expectancy'}, inplace=True)

    print(f"   ✓ Final dataset: {len(data)} rows, {len(data.columns)} columns")

    # Data quality summary
    print("\n6. Data Quality Summary:")
    print(f"   Countries: {data['country'].nunique()}")
    print(f"   Years: {data['year'].min()} - {data['year'].max()}")
    print(f"   Total observations: {len(data)}")

    # Missing values by column
    print("\n7. Missing Values by Feature:")
    feature_cols = [col for col in data.columns if col not in ['country', 'year']]
    for col in feature_cols:
        missing = data[col].isna().sum()
        pct = (missing / len(data)) * 100
        print(f"   {col:25s}: {missing:4d} ({pct:5.1f}%)")

    # Remove rows with too many missing values
    print("\n8. Cleaning data (removing rows with >2 missing features)...")
    min_non_null = len(feature_cols) - 2
    data_clean = data.dropna(thresh=len(data.columns) - 2)
    print(f"   ✓ Clean dataset: {len(data_clean)} rows ({len(data) - len(data_clean)} rows removed)")

    # Save to file
    output_file = project_root / 'datasets' / 'processed' / 'merged_features_and_target.csv'
    data_clean.to_csv(output_file, index=False)
    print(f"\n9. Saved merged dataset to: {output_file}")

    # Final summary
    print("\n" + "=" * 80)
    print(" DATASET READY FOR MACHINE LEARNING")
    print("=" * 80)
    print(f"\nShape: {data_clean.shape}")
    print(f"Features: {[col for col in data_clean.columns if col not in ['country', 'year', 'life_expectancy']]}")
    print(f"Target: life_expectancy")
    print(f"\nCountry coverage: {data_clean['country'].nunique()} countries")
    print(f"Countries: {sorted(data_clean['country'].unique())[:10]}...")
    print(f"\nYear range: {data_clean['year'].min()} - {data_clean['year'].max()}")
    print(f"Temporal coverage: {data_clean['year'].nunique()} years")

    # Basic statistics
    print("\n" + "-" * 80)
    print("SUMMARY STATISTICS")
    print("-" * 80)
    print(data_clean[feature_cols].describe().round(2))

    return data_clean


if __name__ == '__main__':
    df = merge_all_features()

    print("\n" + "=" * 80)
    print(" Next Steps:")
    print("=" * 80)
    print("1. Open Jupyter notebook for exploratory data analysis")
    print("2. Visualize correlations between features and life expectancy")
    print("3. Create lagged features and temporal trends")
    print("4. Build prediction models (Random Forest, XGBoost, etc.)")
    print("5. Evaluate model performance and feature importance")
    print("\nMerged data saved to: datasets/processed/merged_features_and_target.csv")
    print("=" * 80)
