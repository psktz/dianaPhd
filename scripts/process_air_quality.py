#!/usr/bin/env python3
"""
Process air quality data (PM10 and PM2.5) from Eurostat CSV file.

Input: Eurostat-sdg_11_50 time series.csv
Output: air_quality.csv with columns: country, year, value, particle_type, metric_name, unit, source_file
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import re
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


def extract_particle_and_country(column_name: str) -> tuple:
    """
    Extract particle type (PM10 or PM2.5) and country code from column name.

    Example: "Annual – Particulates < 10µm – Austria (Eurostat/sdg_11_50/A.PM10.AT)"
    Returns: ("PM10", "AT", "Austria")

    Args:
        column_name: Column header string

    Returns:
        Tuple of (particle_type, country_code, country_name)
    """
    # Extract particle type
    if 'PM10' in column_name or '< 10µm' in column_name:
        particle_type = 'PM10'
    elif 'PM2.5' in column_name or 'PM2_5' in column_name or '< 2.5µm' in column_name:
        particle_type = 'PM2.5'
    else:
        particle_type = None

    # Extract country code (last part after the dot, e.g., AT, BE)
    match = re.search(r'\.([A-Z0-9_]+)\)', column_name)
    country_code = match.group(1) if match else None

    # Extract country name (between last – and opening parenthesis)
    # Split by '–' and take the last part before '('
    if '–' in column_name and '(' in column_name:
        parts = column_name.split('–')
        last_part = parts[-1]  # Get everything after the last '–'
        # Extract text before the opening parenthesis
        country_name = last_part.split('(')[0].strip()
    else:
        country_name = None

    return particle_type, country_code, country_name


def process_air_quality():
    """
    Process the Eurostat air quality CSV file.

    Steps:
    1. Read CSV file
    2. Parse column headers to extract particle type and country
    3. Transform from wide to long format
    4. Handle 'NA' string values → NaN
    5. Add metadata columns
    6. Save processed CSV and quality report
    """
    # Define paths
    project_root = Path(__file__).parent.parent
    input_file = project_root / 'datasets' / 'raw' / 'Eurostat-sdg_11_50 time series.csv'
    output_dir = project_root / 'datasets' / 'processed' / 'country'
    metadata_dir = project_root / 'datasets' / 'processed' / 'metadata'

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Reading air quality data from {input_file}")

    # Read CSV
    df = pd.read_csv(input_file)

    logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")

    # First column is 'period' (years), rest are countries
    year_column = df.columns[0]
    data_columns = df.columns[1:]

    # Parse column headers to create a mapping
    column_mapping = {}
    for col in data_columns:
        particle_type, country_code, country_name = extract_particle_and_country(col)
        column_mapping[col] = {
            'particle_type': particle_type,
            'country_code': country_code,
            'country_name': country_name
        }

    logger.info(f"Parsed {len(column_mapping)} country-particle combinations")

    # Reshape from wide to long format
    data_rows = []

    for idx, row in df.iterrows():
        year = row[year_column]

        for col in data_columns:
            value = row[col]

            # Get metadata for this column
            col_info = column_mapping[col]

            data_rows.append({
                'country': col_info['country_name'],
                'country_code': col_info['country_code'],
                'year': year,
                'value': value,
                'particle_type': col_info['particle_type'],
                'metric_name': 'air_quality',
                'unit': 'µg/m³',
                'source_file': 'Eurostat-sdg_11_50 time series.csv'
            })

    # Create DataFrame
    df_long = pd.DataFrame(data_rows)

    logger.info(f"Reshaped to long format: {len(df_long)} rows")

    # Clean data
    logger.info("Cleaning data...")

    # Handle 'NA' strings and convert to numeric
    df_long = clean_numeric_values(df_long, 'value')

    # Standardize country names
    df_long = standardize_country_names(df_long, 'country')

    # Standardize year format
    df_long = standardize_year_format(df_long, 'year')

    # Remove rows where country is missing
    df_long = df_long[df_long['country'].notna() & (df_long['country'] != 'nan')]

    # Remove rows where particle_type is missing
    df_long = df_long[df_long['particle_type'].notna()]

    # Sort by country, year, particle_type
    df_long = df_long.sort_values(['country', 'year', 'particle_type'])

    # Reset index
    df_long = df_long.reset_index(drop=True)

    logger.info(f"After cleaning: {len(df_long)} rows, {df_long['country'].nunique()} countries")

    # Summary statistics
    logger.info("\nData Summary:")
    logger.info(f"  Countries: {df_long['country'].nunique()}")
    logger.info(f"  Years: {df_long['year'].min()} to {df_long['year'].max()}")
    logger.info(f"  Particle types: {df_long['particle_type'].unique().tolist()}")
    logger.info(f"  Missing values: {df_long['value'].isna().sum()} ({df_long['value'].isna().sum()/len(df_long)*100:.1f}%)")
    logger.info(f"  Value range: {df_long['value'].min():.1f} to {df_long['value'].max():.1f} µg/m³")

    # Save processed CSV
    output_file = output_dir / 'air_quality.csv'
    df_long.to_csv(output_file, index=False)
    logger.info(f"\nSaved processed data to {output_file}")

    # Generate quality report
    quality_report_path = metadata_dir / 'air_quality_quality_report.json'
    report = generate_quality_report(
        df_long,
        quality_report_path,
        'Eurostat-sdg_11_50 time series.csv',
        'air_quality'
    )

    logger.info(f"Generated quality report: {quality_report_path}")

    # Also save metadata about the file
    metadata = {
        'source': 'Eurostat SDG 11.50',
        'description': 'Annual population-weighted concentration of particulate matter (PM10 and PM2.5)',
        'unit': 'µg/m³',
        'particle_types': ['PM10', 'PM2.5'],
        'temporal_coverage': f"{df_long['year'].min()} - {df_long['year'].max()}",
        'countries_count': int(df_long['country'].nunique()),
        'reference': 'https://ec.europa.eu/eurostat/databrowser/view/sdg_11_50'
    }

    import json
    metadata_file = metadata_dir / 'air_quality_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved metadata to {metadata_file}")
    logger.info("\nProcessing complete!")

    return df_long


if __name__ == '__main__':
    process_air_quality()
