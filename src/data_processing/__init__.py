"""Data processing utilities for Eurostat environmental datasets."""

from .utils import (
    extract_metadata,
    remove_empty_columns,
    wide_to_long_country,
    wide_to_long_city,
    clean_numeric_values,
    standardize_country_names,
    standardize_year_format,
    validate_data_quality,
    generate_quality_report
)

__all__ = [
    'extract_metadata',
    'remove_empty_columns',
    'wide_to_long_country',
    'wide_to_long_city',
    'clean_numeric_values',
    'standardize_country_names',
    'standardize_year_format',
    'validate_data_quality',
    'generate_quality_report'
]
