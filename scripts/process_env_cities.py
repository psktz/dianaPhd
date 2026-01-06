#!/usr/bin/env python3
"""
Process environmental data for cities and greater cities from Eurostat Excel file.

Input: env_cities_And_greater_cities.xlsx
Output: environmental_cities.csv with columns:
        city, country, year, value, area_type, sheet_name, metric_name, unit, source_file
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import logging
import re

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


# List of known European countries to help identify country rows
EUROPEAN_COUNTRIES = {
    'Belgium', 'Bulgaria', 'Czechia', 'Denmark', 'Germany', 'Estonia', 'Ireland',
    'Greece', 'Spain', 'France', 'Croatia', 'Italy', 'Cyprus', 'Latvia',
    'Lithuania', 'Luxembourg', 'Hungary', 'Malta', 'Netherlands', 'Austria',
    'Poland', 'Portugal', 'Romania', 'Slovenia', 'Slovakia', 'Finland', 'Sweden',
    'United Kingdom', 'Iceland', 'Norway', 'Switzerland', 'Montenegro', 'North Macedonia',
    'Albania', 'Serbia', 'Turkey', 'Bosnia and Herzegovina', 'Liechtenstein', 'Kosovo'
}


def is_country_row(value):
    """Check if a row value is a country name."""
    if pd.isna(value) or not isinstance(value, str):
        return False
    value = value.strip()
    return value in EUROPEAN_COUNTRIES


def extract_city_info(city_string):
    """
    Extract city name and area type from city string.

    Args:
        city_string: String like "Bruxelles/Brussel (greater city)" or "Gent"

    Returns:
        Tuple of (city_name, area_type)
    """
    if pd.isna(city_string) or not isinstance(city_string, str):
        return None, None

    city_string = city_string.strip()

    # Check if it's a greater city
    if '(greater city)' in city_string.lower():
        city_name = re.sub(r'\s*\(greater city\)\s*$', '', city_string, flags=re.IGNORECASE).strip()
        return city_name, 'greater_city'
    else:
        return city_string, 'city'


def process_sheet(df, sheet_name):
    """
    Process a single sheet from the environmental cities file.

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
        'urban_audit_indicator': str(df.iloc[5, 1]) if len(df.columns) > 1 and not pd.isna(df.iloc[5, 1]) else None
    }

    # Extract years from row 7
    year_row = df.iloc[7, :]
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

    logger.info(f"  {sheet_name}: {len(years)} years ({min(years)}-{max(years)})")

    # Process city data starting from row 9
    data_rows = []
    current_country = None
    city_count = 0

    for idx in range(9, len(df)):
        cell_value = df.iloc[idx, 0]

        if pd.isna(cell_value):
            continue

        cell_value = str(cell_value).strip()

        # Check if this is a country row
        if is_country_row(cell_value):
            current_country = cell_value
            continue

        # This is a city row
        if current_country is None:
            # Skip cities without a country assignment
            continue

        city_name, area_type = extract_city_info(cell_value)

        if city_name is None:
            continue

        city_count += 1

        # Extract values for this city
        for year, col_idx in zip(years, year_columns):
            value = df.iloc[idx, col_idx]

            # Handle ':' as missing value indicator
            if value == ':' or value == '':
                value = np.nan

            data_rows.append({
                'city': city_name,
                'country': current_country,
                'year': year,
                'value': value,
                'area_type': area_type,
                'sheet_name': sheet_name,
                'metric_name': 'urban_environment',
                'unit': 'unknown',
                'source_file': 'env_cities_And_greater_cities.xlsx'
            })

    logger.info(f"  {sheet_name}: Processed {city_count} cities")

    return pd.DataFrame(data_rows), metadata_info


def process_env_cities():
    """
    Process the environmental cities Excel file.

    Steps:
    1. Read both data sheets (Sheet 1 and Sheet 2)
    2. Process each sheet separately
    3. Combine all sheets into single DataFrame
    4. Clean and standardize data
    5. Filter out rows with no data
    6. Save processed CSV and quality report
    """
    # Define paths
    project_root = Path(__file__).parent.parent
    input_file = project_root / 'datasets' / 'raw' / 'env_cities_And_greater_cities.xlsx'
    output_dir = project_root / 'datasets' / 'processed' / 'city'
    metadata_dir = project_root / 'datasets' / 'processed' / 'metadata'

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Reading environmental cities data from {input_file}")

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

    # Remove rows where city or country is missing
    df_combined = df_combined[
        df_combined['city'].notna() & (df_combined['city'] != 'nan') &
        df_combined['country'].notna() & (df_combined['country'] != 'nan')
    ]

    # Sort by country, city, year
    df_combined = df_combined.sort_values(['country', 'city', 'year', 'sheet_name'])

    # Reset index
    df_combined = df_combined.reset_index(drop=True)

    logger.info(f"After cleaning: {len(df_combined)} rows")

    # Summary statistics
    logger.info("\nData Summary:")
    logger.info(f"  Countries: {df_combined['country'].nunique()}")
    logger.info(f"  Cities: {df_combined['city'].nunique()}")
    logger.info(f"  Years: {df_combined['year'].min()} to {df_combined['year'].max()}")
    logger.info(f"  Sheets processed: {df_combined['sheet_name'].nunique()}")
    logger.info(f"  Area types: {df_combined['area_type'].unique().tolist()}")
    logger.info(f"  Total rows: {len(df_combined)}")
    logger.info(f"  Missing values: {df_combined['value'].isna().sum()} ({df_combined['value'].isna().sum()/len(df_combined)*100:.1f}%)")

    # Calculate sparsity
    non_missing = df_combined['value'].notna().sum()
    logger.info(f"  Non-missing values: {non_missing} ({non_missing/len(df_combined)*100:.1f}%)")

    if non_missing > 0:
        logger.info(f"  Value range: {df_combined['value'].min():.2f} to {df_combined['value'].max():.2f}")

    # Breakdown by area type
    for area_type in df_combined['area_type'].unique():
        subset = df_combined[df_combined['area_type'] == area_type]
        non_missing_subset = subset['value'].notna().sum()
        logger.info(f"  {area_type}: {len(subset)} rows, {non_missing_subset} non-missing ({non_missing_subset/len(subset)*100:.1f}%)")

    # Save processed CSV
    output_file = output_dir / 'environmental_cities.csv'
    df_combined.to_csv(output_file, index=False)
    logger.info(f"\nSaved processed data to {output_file}")

    # Generate quality report
    quality_report_path = metadata_dir / 'environmental_cities_quality_report.json'
    report = generate_quality_report(
        df_combined,
        quality_report_path,
        'env_cities_And_greater_cities.xlsx',
        'urban_environment'
    )

    logger.info(f"Generated quality report: {quality_report_path}")

    # Save metadata
    import json
    metadata_file = metadata_dir / 'environmental_cities_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(all_metadata, f, indent=2)

    logger.info(f"Saved metadata to {metadata_file}")

    # Save sparsity analysis
    sparsity_report = {
        'total_rows': len(df_combined),
        'missing_values': int(df_combined['value'].isna().sum()),
        'missing_percentage': float(df_combined['value'].isna().sum() / len(df_combined) * 100),
        'non_missing_values': int(non_missing),
        'data_completeness': float(non_missing / len(df_combined) * 100),
        'cities_count': int(df_combined['city'].nunique()),
        'countries_count': int(df_combined['country'].nunique()),
        'sparsity_by_city': {}
    }

    # Calculate sparsity per city
    city_stats = df_combined.groupby('city').agg({
        'value': lambda x: (x.notna().sum(), len(x), x.notna().sum() / len(x) * 100)
    })

    sparsity_file = metadata_dir / 'environmental_cities_sparsity.json'
    with open(sparsity_file, 'w') as f:
        json.dump(sparsity_report, f, indent=2)

    logger.info(f"Saved sparsity analysis to {sparsity_file}")
    logger.info("\nProcessing complete!")

    logger.info("\nIMPORTANT NOTE: This dataset is very sparse. Consider:")
    logger.info("  - Using only cities with sufficient data coverage")
    logger.info("  - Aggregating to country-level statistics")
    logger.info("  - Treating as low-confidence features in ML pipeline")

    return df_combined


if __name__ == '__main__':
    process_env_cities()
