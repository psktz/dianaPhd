"""
Core utilities for processing Eurostat environmental datasets.

This module provides shared functions for:
- Metadata extraction
- Data cleaning and transformation
- Wide-to-long format conversion
- Data validation and quality reporting
"""

import pandas as pd
import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional, List
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def extract_metadata(df: pd.DataFrame, metadata_rows: int = 10) -> Tuple[Dict, int]:
    """
    Extract metadata from top rows of DataFrame.

    Args:
        df: Input DataFrame with headers in first N rows
        metadata_rows: Number of rows containing metadata (default 10)

    Returns:
        dict: Metadata including title, source, units, notes
        int: Row number where actual data starts (0-indexed)
    """
    metadata = {
        'title': None,
        'source': None,
        'unit': None,
        'notes': [],
        'raw_headers': []
    }

    # Extract first rows as potential metadata
    for i in range(min(metadata_rows, len(df))):
        row_values = df.iloc[i].astype(str).tolist()
        # Store raw headers
        metadata['raw_headers'].append(row_values)

        # Look for common metadata patterns
        first_cell = str(df.iloc[i, 0]).strip().lower()
        if first_cell and first_cell not in ['nan', '']:
            if 'title' in first_cell or i == 0:
                metadata['title'] = ' '.join([str(v) for v in row_values if str(v) != 'nan'])
            elif 'source' in first_cell:
                metadata['source'] = ' '.join([str(v) for v in row_values if str(v) != 'nan'])
            elif 'unit' in first_cell:
                metadata['unit'] = ' '.join([str(v) for v in row_values if str(v) != 'nan'])
            else:
                note = ' '.join([str(v) for v in row_values if str(v) != 'nan'])
                if note:
                    metadata['notes'].append(note)

    # Determine where data starts (first row with substantial numeric data)
    data_start_row = metadata_rows
    for i in range(metadata_rows, len(df)):
        numeric_count = pd.to_numeric(df.iloc[i], errors='coerce').notna().sum()
        if numeric_count > 3:  # If more than 3 numeric values, likely data row
            data_start_row = i
            break

    logger.info(f"Metadata extracted. Data starts at row {data_start_row}")
    return metadata, data_start_row


def remove_empty_columns(df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """
    Remove columns that are mostly empty (alternating empty cols pattern).

    Args:
        df: Input DataFrame
        threshold: Fraction of NaN values to consider column empty (default 0.95)

    Returns:
        DataFrame with empty columns removed
    """
    # Calculate the fraction of NaN values per column
    nan_fraction = df.isna().sum() / len(df)

    # Keep columns that have less than threshold NaN values
    cols_to_keep = nan_fraction[nan_fraction < threshold].index.tolist()

    df_cleaned = df[cols_to_keep].copy()

    removed_count = len(df.columns) - len(cols_to_keep)
    logger.info(f"Removed {removed_count} mostly empty columns (>{threshold*100}% NaN)")

    return df_cleaned


def wide_to_long_country(
    df: pd.DataFrame,
    value_name: str,
    data_start_row: int = 11,
    country_col: int = 0
) -> pd.DataFrame:
    """
    Transform country-level data from wide to long format.

    Expected input format:
        Row 0 to data_start_row-1: Metadata
        Row data_start_row+: Data with structure:
            Col 0: Country names
            Col 1+: Years as column headers

    Output format:
        country | year | value | metric_name

    Args:
        df: Input DataFrame
        value_name: Name for the value metric (e.g., 'greenhouse_gas_emissions')
        data_start_row: Row where data begins (0-indexed)
        country_col: Column index containing country names (default 0)

    Returns:
        DataFrame in long format
    """
    # Extract data portion
    df_data = df.iloc[data_start_row:].copy()

    # Reset index
    df_data = df_data.reset_index(drop=True)

    # Extract country names from first column
    df_data.iloc[:, country_col] = df_data.iloc[:, country_col].astype(str)

    # Set the first column as index (countries)
    df_data = df_data.set_index(df_data.columns[country_col])
    df_data.index.name = 'country'

    # Remove the country column from data columns since it's now the index
    df_data = df_data.iloc[:, 1:] if country_col == 0 else df_data.drop(df_data.columns[country_col], axis=1)

    # Convert column names to years (they should be in the first row of data section)
    # Try to extract years from column names or from a header row
    new_columns = []
    for col in df_data.columns:
        col_str = str(col)
        # Try to extract 4-digit year
        import re
        year_match = re.search(r'(19|20)\d{2}', col_str)
        if year_match:
            new_columns.append(int(year_match.group()))
        else:
            new_columns.append(col_str)

    df_data.columns = new_columns

    # Reshape from wide to long
    df_long = df_data.reset_index().melt(
        id_vars=['country'],
        var_name='year',
        value_name='value'
    )

    # Add metric name column
    df_long['metric_name'] = value_name

    # Clean up data types
    df_long = clean_numeric_values(df_long)
    df_long = standardize_year_format(df_long)

    # Remove rows where country is NaN or empty
    df_long = df_long[df_long['country'].notna() & (df_long['country'] != 'nan')]

    logger.info(f"Transformed wide to long format: {len(df_long)} rows, {df_long['country'].nunique()} countries")

    return df_long


def wide_to_long_city(
    df: pd.DataFrame,
    value_name: str,
    data_start_row: int = 11,
    city_col: int = 0,
    country_col: int = 1
) -> pd.DataFrame:
    """
    Transform city-level data from wide to long format.

    Similar to wide_to_long_country but handles city + country columns.

    Output format:
        city | country | year | value | metric_name

    Args:
        df: Input DataFrame
        value_name: Name for the value metric
        data_start_row: Row where data begins (0-indexed)
        city_col: Column index containing city names (default 0)
        country_col: Column index containing country names (default 1)

    Returns:
        DataFrame in long format
    """
    # Extract data portion
    df_data = df.iloc[data_start_row:].copy()
    df_data = df_data.reset_index(drop=True)

    # Extract city and country names
    cities = df_data.iloc[:, city_col].astype(str)
    countries = df_data.iloc[:, country_col].astype(str)

    # Create DataFrame with city and country
    id_vars_df = pd.DataFrame({
        'city': cities,
        'country': countries
    })

    # Get year columns (all columns after country column)
    year_cols_start = max(city_col, country_col) + 1
    df_years = df_data.iloc[:, year_cols_start:].copy()

    # Extract years from column names
    new_columns = []
    for col in df_years.columns:
        col_str = str(col)
        import re
        year_match = re.search(r'(19|20)\d{2}', col_str)
        if year_match:
            new_columns.append(int(year_match.group()))
        else:
            new_columns.append(col_str)

    df_years.columns = new_columns

    # Concatenate id vars with year data
    df_combined = pd.concat([id_vars_df, df_years], axis=1)

    # Reshape from wide to long
    df_long = df_combined.melt(
        id_vars=['city', 'country'],
        var_name='year',
        value_name='value'
    )

    # Add metric name
    df_long['metric_name'] = value_name

    # Clean up
    df_long = clean_numeric_values(df_long)
    df_long = standardize_year_format(df_long)

    # Remove rows where city or country is NaN/empty
    df_long = df_long[
        df_long['city'].notna() & (df_long['city'] != 'nan') &
        df_long['country'].notna() & (df_long['country'] != 'nan')
    ]

    logger.info(f"Transformed city data to long format: {len(df_long)} rows, {df_long['city'].nunique()} cities")

    return df_long


def clean_numeric_values(df: pd.DataFrame, value_column: str = 'value') -> pd.DataFrame:
    """
    Clean numeric values: handle 'NA', ':', '-', etc.
    Convert to proper numeric type or NaN.

    Args:
        df: DataFrame with value column to clean
        value_column: Name of the column containing values

    Returns:
        DataFrame with cleaned numeric values
    """
    if value_column not in df.columns:
        return df

    # Replace common non-numeric placeholders with NaN
    df[value_column] = df[value_column].replace(['NA', 'na', ':', '-', '', ' '], np.nan)

    # Convert to numeric, coercing errors to NaN
    df[value_column] = pd.to_numeric(df[value_column], errors='coerce')

    return df


def standardize_country_names(df: pd.DataFrame, country_column: str = 'country') -> pd.DataFrame:
    """
    Standardize country names to consistent naming.

    Args:
        df: DataFrame with country column
        country_column: Name of the country column

    Returns:
        DataFrame with standardized country names
    """
    if country_column not in df.columns:
        return df

    # Common country name mappings
    country_mapping = {
        'Czechia': 'Czech Republic',
        'T\u00fcrkiye': 'Turkey',
        'Türkiye': 'Turkey',
        'Macedonia': 'North Macedonia',
        'FYROM': 'North Macedonia'
    }

    # Apply mapping
    df[country_column] = df[country_column].replace(country_mapping)

    # Strip whitespace
    df[country_column] = df[country_column].str.strip()

    return df


def standardize_year_format(df: pd.DataFrame, year_column: str = 'year') -> pd.DataFrame:
    """
    Ensure years are in consistent format (YYYY as integer).

    Args:
        df: DataFrame with year column
        year_column: Name of the year column

    Returns:
        DataFrame with standardized year format
    """
    if year_column not in df.columns:
        return df

    # Convert to numeric, handling any string years
    df[year_column] = pd.to_numeric(df[year_column], errors='coerce')

    # Convert to integer where not NaN
    df[year_column] = df[year_column].astype('Int64')  # Nullable integer type

    return df


def validate_data_quality(
    df: pd.DataFrame,
    min_year: int = 1990,
    max_year: int = 2025,
    required_columns: Optional[List[str]] = None
) -> Dict:
    """
    Validate data quality and return quality metrics.

    Args:
        df: DataFrame to validate
        min_year: Minimum valid year
        max_year: Maximum valid year
        required_columns: List of required column names

    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'metrics': {}
    }

    # Check required columns
    if required_columns:
        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            validation_results['valid'] = False
            validation_results['errors'].append(f"Missing required columns: {missing_cols}")

    # Check year range
    if 'year' in df.columns:
        years = df['year'].dropna()
        if len(years) > 0:
            invalid_years = years[(years < min_year) | (years > max_year)]
            if len(invalid_years) > 0:
                validation_results['warnings'].append(
                    f"Found {len(invalid_years)} rows with years outside range [{min_year}, {max_year}]"
                )

    # Check for duplicates
    id_cols = [col for col in ['country', 'city', 'year', 'metric_name'] if col in df.columns]
    if id_cols:
        duplicates = df[df.duplicated(subset=id_cols, keep=False)]
        if len(duplicates) > 0:
            validation_results['warnings'].append(
                f"Found {len(duplicates)} duplicate rows based on {id_cols}"
            )

    # Value range checks
    if 'value' in df.columns:
        values = df['value'].dropna()
        if len(values) > 0:
            validation_results['metrics']['value_min'] = float(values.min())
            validation_results['metrics']['value_max'] = float(values.max())
            validation_results['metrics']['value_mean'] = float(values.mean())
            validation_results['metrics']['value_std'] = float(values.std())

    return validation_results


def generate_quality_report(
    df: pd.DataFrame,
    output_path: Path,
    source_file: str,
    metric_name: str
) -> Dict:
    """
    Generate comprehensive data quality report.

    Args:
        df: Processed DataFrame
        output_path: Path to save quality report JSON
        source_file: Original source filename
        metric_name: Name of the metric

    Returns:
        Dictionary containing quality report
    """
    report = {
        'file': source_file,
        'metric_name': metric_name,
        'processed_date': datetime.now().isoformat(),
        'total_rows': len(df),
        'columns': list(df.columns)
    }

    # Country/city statistics
    if 'country' in df.columns:
        countries = df['country'].dropna().unique()
        report['countries'] = {
            'count': len(countries),
            'list': sorted(countries.tolist())
        }

    if 'city' in df.columns:
        cities = df['city'].dropna().unique()
        report['cities'] = {
            'count': len(cities)
        }

    # Year range
    if 'year' in df.columns:
        years = df['year'].dropna()
        if len(years) > 0:
            report['year_range'] = [int(years.min()), int(years.max())]
            report['years_covered'] = sorted([int(y) for y in years.unique()])

    # Completeness statistics
    if 'value' in df.columns:
        total_values = len(df)
        missing_values = df['value'].isna().sum()
        report['completeness'] = {
            'overall': float((total_values - missing_values) / total_values),
            'missing_count': int(missing_values),
            'missing_percentage': float(missing_values / total_values * 100)
        }

        # Completeness by country
        if 'country' in df.columns:
            completeness_by_country = df.groupby('country').apply(
                lambda x: (x['value'].notna().sum() / len(x))
            ).to_dict()
            report['completeness']['by_country'] = {
                k: float(v) for k, v in completeness_by_country.items()
            }

        # Completeness by year
        if 'year' in df.columns:
            completeness_by_year = df.groupby('year').apply(
                lambda x: (x['value'].notna().sum() / len(x))
            ).to_dict()
            report['completeness']['by_year'] = {
                int(k): float(v) for k, v in completeness_by_year.items()
            }

    # Value statistics
    if 'value' in df.columns:
        values = df['value'].dropna()
        if len(values) > 0:
            report['value_statistics'] = {
                'min': float(values.min()),
                'max': float(values.max()),
                'mean': float(values.mean()),
                'median': float(values.median()),
                'std': float(values.std()),
                'q25': float(values.quantile(0.25)),
                'q75': float(values.quantile(0.75))
            }

            # Detect potential outliers (values > 3 std from mean)
            mean = values.mean()
            std = values.std()
            outliers = df[np.abs(df['value'] - mean) > 3 * std]
            if len(outliers) > 0:
                report['anomalies'] = {
                    'outlier_count': len(outliers),
                    'outlier_percentage': float(len(outliers) / len(df) * 100)
                }

    # Save report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)

    logger.info(f"Quality report saved to {output_path}")

    return report
