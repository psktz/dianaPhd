#!/usr/bin/env python3
"""
Process greenhouse gas emissions data from Eurostat Excel file.

Input: greenhouse_gas.xlsx (4 data sheets + 1 summary sheet)
Output: greenhouse_gas_emissions.csv with columns:
        country, year, value, metric_type, sheet_name, metric_name, unit, source_file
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
    Process a single sheet from the greenhouse gas file.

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
        'source_sectors': str(df.iloc[5, 1]) if len(df.columns) > 1 and not pd.isna(df.iloc[5, 1]) else None,
        'unit': str(df.iloc[6, 1]) if len(df.columns) > 1 and not pd.isna(df.iloc[6, 1]) else None
    }

    # Extract years from row 8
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

    # Extract country data (starting from row 10)
    country_data_start = 10
    countries_df = df.iloc[country_data_start:, 0].copy()
    countries_df = countries_df.dropna()

    # Check first few values to determine if this is indexed data (base 100)
    # Indexed data will have values around 100 in the first year column
    first_values = []
    for idx in countries_df.index[:5]:  # Check first 5 countries
        val = df.iloc[idx, year_columns[0]]
        if pd.notna(val) and val != ':':
            try:
                first_values.append(float(val))
            except:
                pass

    # If average of first values is around 100 (between 90 and 110), it's likely indexed data
    is_indexed = False
    if first_values:
        avg_val = sum(first_values) / len(first_values)
        is_indexed = 90 <= avg_val <= 110

    metric_type = 'indexed' if is_indexed else 'absolute'

    logger.info(f"  {sheet_name}: {len(countries_df)} countries, {len(years)} years ({min(years)}-{max(years)}), type: {metric_type}")

    # Build long format data
    data_rows = []

    for idx in countries_df.index:
        country = str(df.iloc[idx, 0])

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
                'metric_type': metric_type,
                'sheet_name': sheet_name,
                'metric_name': 'greenhouse_gas_emissions',
                'unit': metadata_info['unit'] if metadata_info['unit'] and metadata_info['unit'] != 'nan' else 'unknown',
                'source_file': 'greenhouse_gas.xlsx'
            })

    return pd.DataFrame(data_rows), metadata_info


def process_greenhouse_gas():
    """
    Process the greenhouse gas emissions Excel file.

    Steps:
    1. Read all data sheets (Sheet 1-4)
    2. Process each sheet separately
    3. Combine all sheets into single DataFrame
    4. Clean and standardize data
    5. Save processed CSV and quality report
    """
    # Define paths
    project_root = Path(__file__).parent.parent
    input_file = project_root / 'datasets' / 'raw' / 'greenhouse_gas.xlsx'
    output_dir = project_root / 'datasets' / 'processed' / 'country'
    metadata_dir = project_root / 'datasets' / 'processed' / 'metadata'

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Reading greenhouse gas data from {input_file}")

    # Get list of sheets
    xl_file = pd.ExcelFile(input_file)
    data_sheets = [sheet for sheet in xl_file.sheet_names if sheet.startswith('Sheet')]

    logger.info(f"Found {len(data_sheets)} data sheets: {data_sheets}")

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

    # Sort by country, year, sheet
    df_combined = df_combined.sort_values(['country', 'year', 'sheet_name'])

    # Reset index
    df_combined = df_combined.reset_index(drop=True)

    logger.info(f"After cleaning: {len(df_combined)} rows, {df_combined['country'].nunique()} countries")

    # Summary statistics
    logger.info("\nData Summary:")
    logger.info(f"  Countries: {df_combined['country'].nunique()}")
    logger.info(f"  Years: {df_combined['year'].min()} to {df_combined['year'].max()}")
    logger.info(f"  Sheets processed: {df_combined['sheet_name'].nunique()}")
    logger.info(f"  Metric types: {df_combined['metric_type'].unique().tolist()}")
    logger.info(f"  Missing values: {df_combined['value'].isna().sum()} ({df_combined['value'].isna().sum()/len(df_combined)*100:.1f}%)")

    if df_combined['value'].notna().sum() > 0:
        logger.info(f"  Value range: {df_combined['value'].min():.2f} to {df_combined['value'].max():.2f}")

    # Breakdown by metric type
    for metric_type in df_combined['metric_type'].unique():
        subset = df_combined[df_combined['metric_type'] == metric_type]
        logger.info(f"  {metric_type}: {len(subset)} rows, value range: {subset['value'].min():.2f} to {subset['value'].max():.2f}")

    # Save processed CSV
    output_file = output_dir / 'greenhouse_gas_emissions.csv'
    df_combined.to_csv(output_file, index=False)
    logger.info(f"\nSaved processed data to {output_file}")

    # Generate quality report
    quality_report_path = metadata_dir / 'greenhouse_gas_emissions_quality_report.json'
    report = generate_quality_report(
        df_combined,
        quality_report_path,
        'greenhouse_gas.xlsx',
        'greenhouse_gas_emissions'
    )

    logger.info(f"Generated quality report: {quality_report_path}")

    # Save metadata
    import json
    metadata_file = metadata_dir / 'greenhouse_gas_emissions_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(all_metadata, f, indent=2)

    logger.info(f"Saved metadata to {metadata_file}")
    logger.info("\nProcessing complete!")

    return df_combined


if __name__ == '__main__':
    process_greenhouse_gas()
