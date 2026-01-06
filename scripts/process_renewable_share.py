#!/usr/bin/env python3
"""
Process renewable energy share data from Eurostat Excel file.

Input: share_of_Renewabled.xlsx
Output: renewable_energy_share.csv with columns: country, year, value, metric_name, unit, source_file
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import logging

# Add parent directory to path to import from src
sys.path.append(str(Path(__file__).parent.parent))

from src.data_processing.utils import (
    extract_metadata,
    remove_empty_columns,
    clean_numeric_values,
    standardize_country_names,
    standardize_year_format,
    generate_quality_report
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def process_renewable_share():
    """
    Process the renewable energy share Excel file.

    Steps:
    1. Read Excel file
    2. Extract metadata from rows 0-7
    3. Extract year headers from row 8
    4. Extract country data starting from row 10
    5. Remove empty columns
    6. Transform wide to long format
    7. Clean and standardize data
    8. Save processed CSV and quality report
    """
    # Define paths
    project_root = Path(__file__).parent.parent
    input_file = project_root / 'datasets' / 'raw' / 'share_of_Renewabled.xlsx'
    output_dir = project_root / 'datasets' / 'processed' / 'country'
    metadata_dir = project_root / 'datasets' / 'processed' / 'metadata'

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Reading renewable energy share data from {input_file}")

    # Read Excel file (Sheet 1) without headers
    df = pd.read_excel(input_file, sheet_name='Sheet 1', header=None)

    logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")

    # Extract metadata from first 7 rows
    metadata_info = {
        'extraction_date': str(df.iloc[0, 0]) if not pd.isna(df.iloc[0, 0]) else None,
        'dataset': str(df.iloc[1, 1]) if len(df.columns) > 1 and not pd.isna(df.iloc[1, 1]) else None,
        'last_updated': str(df.iloc[2, 1]) if len(df.columns) > 1 and not pd.isna(df.iloc[2, 1]) else None,
        'time_frequency': str(df.iloc[4, 1]) if len(df.columns) > 1 and not pd.isna(df.iloc[4, 1]) else None,
        'energy_balance': str(df.iloc[5, 1]) if len(df.columns) > 1 and not pd.isna(df.iloc[5, 1]) else None,
        'unit': str(df.iloc[6, 1]) if len(df.columns) > 1 and not pd.isna(df.iloc[6, 1]) else None
    }

    logger.info(f"Metadata extracted: {metadata_info}")

    # Extract years from row 8 (index 8)
    year_row = df.iloc[8, :]
    years = []
    year_columns = []

    for idx, val in enumerate(year_row):
        if pd.notna(val) and val != 'TIME':
            try:
                year = int(val)
                years.append(year)
                year_columns.append(idx)
            except (ValueError, TypeError):
                pass

    logger.info(f"Found {len(years)} years: {min(years)} to {max(years)}")

    # Extract country data (starting from row 10, index 10)
    country_data_start = 10
    countries_df = df.iloc[country_data_start:, 0].copy()  # Column 0 has country names

    # Remove NaN country rows
    countries_df = countries_df.dropna()

    logger.info(f"Found {len(countries_df)} countries/regions")

    # Build long format data
    data_rows = []

    for idx in countries_df.index:
        country = str(df.iloc[idx, 0])

        # Skip if country is nan or empty
        if pd.isna(country) or country.strip() == '':
            continue

        for year, col_idx in zip(years, year_columns):
            value = df.iloc[idx, col_idx]

            # Handle ':' as missing value indicator
            if value == ':':
                value = np.nan

            data_rows.append({
                'country': country.strip(),
                'year': year,
                'value': value,
                'metric_name': 'renewable_energy_share',
                'unit': metadata_info['unit'] if metadata_info['unit'] else 'percent',
                'source_file': 'share_of_Renewabled.xlsx'
            })

    # Create DataFrame
    df_long = pd.DataFrame(data_rows)

    logger.info(f"Created long format: {len(df_long)} rows")

    # Clean data
    logger.info("Cleaning data...")

    # Clean numeric values
    df_long = clean_numeric_values(df_long, 'value')

    # Standardize country names
    df_long = standardize_country_names(df_long, 'country')

    # Standardize year format
    df_long = standardize_year_format(df_long, 'year')

    # Remove rows where country is missing
    df_long = df_long[df_long['country'].notna() & (df_long['country'] != 'nan')]

    # Sort by country and year
    df_long = df_long.sort_values(['country', 'year'])

    # Reset index
    df_long = df_long.reset_index(drop=True)

    logger.info(f"After cleaning: {len(df_long)} rows, {df_long['country'].nunique()} countries")

    # Summary statistics
    logger.info("\nData Summary:")
    logger.info(f"  Countries: {df_long['country'].nunique()}")
    logger.info(f"  Years: {df_long['year'].min()} to {df_long['year'].max()}")
    logger.info(f"  Missing values: {df_long['value'].isna().sum()} ({df_long['value'].isna().sum()/len(df_long)*100:.1f}%)")

    if df_long['value'].notna().sum() > 0:
        logger.info(f"  Value range: {df_long['value'].min():.2f} to {df_long['value'].max():.2f}%")

    # Save processed CSV
    output_file = output_dir / 'renewable_energy_share.csv'
    df_long.to_csv(output_file, index=False)
    logger.info(f"\nSaved processed data to {output_file}")

    # Generate quality report
    quality_report_path = metadata_dir / 'renewable_energy_share_quality_report.json'
    report = generate_quality_report(
        df_long,
        quality_report_path,
        'share_of_Renewabled.xlsx',
        'renewable_energy_share'
    )

    logger.info(f"Generated quality report: {quality_report_path}")

    # Save metadata
    import json
    metadata_file = metadata_dir / 'renewable_energy_share_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(metadata_info, f, indent=2)

    logger.info(f"Saved metadata to {metadata_file}")
    logger.info("\nProcessing complete!")

    return df_long


if __name__ == '__main__':
    process_renewable_share()
