#!/usr/bin/env python3
"""
Process life expectancy data from Eurostat Excel file.

Input: life_expectancy.xlsx (15 data sheets + 1 summary)
Output: life_expectancy.csv with columns:
        country, year, value, sex, age_class, metric_name, unit, source_file

Notes:
- Sheet 1 (Total sex, Life expectancy at birth) is the most commonly used metric
- Use --birth-only flag to process only life expectancy at birth
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import logging

# Add parent directory to path to import from src
sys.path.append(str(Path(__file__).parent.parent))

from src.data_processing.utils import (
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


def process_sheet(df, sheet_name):
    """
    Process a single sheet from the life expectancy file.

    Args:
        df: DataFrame for the sheet
        sheet_name: Name of the sheet

    Returns:
        DataFrame in long format for this sheet
    """
    # Extract metadata
    metadata_info = {
        'extraction_date': str(df.iloc[0, 0]) if not pd.isna(df.iloc[0, 0]) else None,
        'dataset': str(df.iloc[1, 1]) if len(df.columns) > 1 and not pd.isna(df.iloc[1, 1]) else None,
        'last_updated': str(df.iloc[2, 1]) if len(df.columns) > 1 and not pd.isna(df.iloc[2, 1]) else None,
        'time_frequency': str(df.iloc[4, 2]) if len(df.columns) > 2 and not pd.isna(df.iloc[4, 2]) else None,
        'unit': str(df.iloc[5, 2]) if len(df.columns) > 2 and not pd.isna(df.iloc[5, 2]) else None,
        'sex': str(df.iloc[6, 2]) if len(df.columns) > 2 and not pd.isna(df.iloc[6, 2]) else None,
        'age_class': str(df.iloc[7, 2]) if len(df.columns) > 2 and not pd.isna(df.iloc[7, 2]) else None
    }

    sex = metadata_info['sex']
    age_class = metadata_info['age_class']

    # Extract years from row 9
    year_row = df.iloc[9, :]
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

    logger.info(f"  {sheet_name}: Sex={sex}, Age={age_class}, {len(years)} years ({min(years)}-{max(years)})")

    # Extract country data (starting from row 11)
    country_data_start = 11

    # Find where the data ends (before "Special value" footer)
    data_end = len(df)
    for idx in range(country_data_start, len(df)):
        cell_value = df.iloc[idx, 0]
        if pd.notna(cell_value) and str(cell_value).strip() in ['Special value', 'Observation flags:']:
            data_end = idx
            break

    countries_df = df.iloc[country_data_start:data_end, 0].copy()
    countries_df = countries_df.dropna()

    # Build long format data
    data_rows = []

    for idx in countries_df.index:
        country = str(df.iloc[idx, 0])

        if pd.isna(country) or country.strip() == '':
            continue

        for year, col_idx in zip(years, year_columns):
            value = df.iloc[idx, col_idx]

            # Handle ':' as missing value indicator
            if value == ':' or value == '':
                value = np.nan

            data_rows.append({
                'country': country.strip(),
                'year': year,
                'value': value,
                'sex': sex,
                'age_class': age_class,
                'metric_name': 'life_expectancy',
                'unit': metadata_info['unit'] if metadata_info['unit'] and metadata_info['unit'] != 'nan' else 'years',
                'source_file': 'life_expectancy.xlsx'
            })

    return pd.DataFrame(data_rows), metadata_info


def process_life_expectancy(birth_only=False):
    """
    Process the life expectancy Excel file.

    Args:
        birth_only: If True, only process life expectancy at birth (Sheet 1)

    Steps:
    1. Read all data sheets (or just Sheet 1 if birth_only=True)
    2. Process each sheet separately
    3. Combine all sheets into single DataFrame
    4. Clean and standardize data
    5. Save processed CSV and quality report
    """
    # Define paths
    project_root = Path(__file__).parent.parent
    input_file = project_root / 'datasets' / 'raw' / 'life_expectancy.xlsx'
    output_dir = project_root / 'datasets' / 'processed' / 'country'
    metadata_dir = project_root / 'datasets' / 'processed' / 'metadata'

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Reading life expectancy data from {input_file}")
    logger.info(f"Birth only mode: {birth_only}")

    # Get list of sheets
    xl_file = pd.ExcelFile(input_file)

    if birth_only:
        # Only process Sheet 1 (Total sex, Life expectancy at birth)
        data_sheets = ['Sheet 1']
        logger.info("Processing only life expectancy at birth (Sheet 1)")
    else:
        data_sheets = [sheet for sheet in xl_file.sheet_names if sheet.startswith('Sheet')]
        logger.info(f"Processing all {len(data_sheets)} data sheets")

    # Process each sheet
    all_data = []
    all_metadata = {}

    for sheet_name in data_sheets:
        logger.info(f"Processing {sheet_name}...")
        df = pd.read_excel(input_file, sheet_name=sheet_name, header=None)
        sheet_data, sheet_metadata = process_sheet(df, sheet_name)
        all_data.append(sheet_data)
        all_metadata[sheet_name] = sheet_metadata

    # Combine all sheets
    df_combined = pd.concat(all_data, ignore_index=True)

    logger.info(f"\nCombined all sheets: {len(df_combined)} total rows")

    # Clean data
    logger.info("Cleaning data...")

    # Clean numeric values
    df_combined = clean_numeric_values(df_combined, 'value')

    # Standardize country names
    df_combined = standardize_country_names(df_combined, 'country')

    # Standardize year format
    df_combined = standardize_year_format(df_combined, 'year')

    # Remove rows where country is missing
    df_combined = df_combined[df_combined['country'].notna() & (df_combined['country'] != 'nan')]

    # Sort by country, year, sex, age_class
    df_combined = df_combined.sort_values(['country', 'year', 'sex', 'age_class'])

    # Reset index
    df_combined = df_combined.reset_index(drop=True)

    logger.info(f"After cleaning: {len(df_combined)} rows, {df_combined['country'].nunique()} countries")

    # Summary statistics
    logger.info("\nData Summary:")
    logger.info(f"  Countries: {df_combined['country'].nunique()}")
    logger.info(f"  Years: {df_combined['year'].min()} to {df_combined['year'].max()}")
    logger.info(f"  Sex categories: {df_combined['sex'].unique().tolist()}")
    logger.info(f"  Age classes: {df_combined['age_class'].unique().tolist()}")
    logger.info(f"  Missing values: {df_combined['value'].isna().sum()} ({df_combined['value'].isna().sum()/len(df_combined)*100:.1f}%)")

    if df_combined['value'].notna().sum() > 0:
        logger.info(f"  Value range: {df_combined['value'].min():.2f} to {df_combined['value'].max():.2f} years")

    # Breakdown by sex
    for sex in df_combined['sex'].unique():
        subset = df_combined[df_combined['sex'] == sex]
        non_missing = subset['value'].notna().sum()
        logger.info(f"  {sex}: {len(subset)} rows, {non_missing} non-missing ({non_missing/len(subset)*100:.1f}%)")

    # Save processed CSV
    output_file = output_dir / 'life_expectancy.csv'
    df_combined.to_csv(output_file, index=False)
    logger.info(f"\nSaved processed data to {output_file}")

    # Generate quality report
    quality_report_path = metadata_dir / 'life_expectancy_quality_report.json'
    report = generate_quality_report(
        df_combined,
        quality_report_path,
        'life_expectancy.xlsx',
        'life_expectancy'
    )

    logger.info(f"Generated quality report: {quality_report_path}")

    # Save metadata
    import json
    metadata_file = metadata_dir / 'life_expectancy_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(all_metadata, f, indent=2)

    logger.info(f"Saved metadata to {metadata_file}")

    # If birth_only, also save a simplified version
    if birth_only:
        birth_df = df_combined[['country', 'year', 'value', 'unit', 'source_file']].copy()
        birth_file = output_dir / 'life_expectancy_at_birth.csv'
        birth_df.to_csv(birth_file, index=False)
        logger.info(f"Saved simplified birth-only data to {birth_file}")

    logger.info("\nProcessing complete!")
    logger.info("\nRECOMMENDATION: For life expectancy prediction models, use:")
    logger.info("  - Filter for sex='Total' and age_class='Less than 1 year' (life expectancy at birth)")
    logger.info("  - Or use the --birth-only flag to process only that metric")

    return df_combined


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Process Eurostat life expectancy data.'
    )
    parser.add_argument(
        '--birth-only',
        action='store_true',
        help='Process only life expectancy at birth (Total sex, age < 1 year)'
    )

    args = parser.parse_args()

    process_life_expectancy(birth_only=args.birth_only)
