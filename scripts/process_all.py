#!/usr/bin/env python3
"""
Master script to process all Eurostat environmental datasets.

This script runs all individual processing scripts in sequence:
1. Air quality (PM10/PM2.5)
2. Renewable energy share
3. Energy productivity
4. Greenhouse gas emissions
5. Life expectancy (target variable)
6. Environmental cities data (optional)

Usage:
    python scripts/process_all.py
    or
    python scripts/process_all.py --skip-cities  # Skip city-level processing
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Import processing functions
from process_air_quality import process_air_quality
from process_renewable_share import process_renewable_share
from process_energy_productivity import process_energy_productivity
from process_greenhouse_gas import process_greenhouse_gas
from process_life_expectancy import process_life_expectancy
from process_env_cities import process_env_cities

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_header(title):
    """Print a formatted header."""
    separator = "=" * 80
    print(f"\n{separator}")
    print(f" {title}")
    print(f"{separator}\n")


def process_all_datasets(skip_cities=False):
    """
    Process all environmental datasets.

    Args:
        skip_cities: If True, skip city-level data processing

    Returns:
        Dictionary with processing results
    """
    start_time = datetime.now()
    results = {}

    print_header("EUROSTAT ENVIRONMENTAL DATA PROCESSING")
    logger.info(f"Started processing at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Skip cities: {skip_cities}")

    # 1. Process air quality
    print_header("1/6 - Processing Air Quality Data (PM10 & PM2.5)")
    try:
        df_air = process_air_quality()
        results['air_quality'] = {
            'status': 'success',
            'rows': len(df_air),
            'countries': df_air['country'].nunique()
        }
        logger.info("✓ Air quality processing completed successfully")
    except Exception as e:
        results['air_quality'] = {'status': 'failed', 'error': str(e)}
        logger.error(f"✗ Air quality processing failed: {e}")

    # 2. Process renewable energy share
    print_header("2/6 - Processing Renewable Energy Share Data")
    try:
        df_renewable = process_renewable_share()
        results['renewable_share'] = {
            'status': 'success',
            'rows': len(df_renewable),
            'countries': df_renewable['country'].nunique()
        }
        logger.info("✓ Renewable energy processing completed successfully")
    except Exception as e:
        results['renewable_share'] = {'status': 'failed', 'error': str(e)}
        logger.error(f"✗ Renewable energy processing failed: {e}")

    # 3. Process energy productivity
    print_header("3/6 - Processing Energy Productivity Data")
    try:
        df_energy = process_energy_productivity()
        results['energy_productivity'] = {
            'status': 'success',
            'rows': len(df_energy),
            'countries': df_energy['country'].nunique()
        }
        logger.info("✓ Energy productivity processing completed successfully")
    except Exception as e:
        results['energy_productivity'] = {'status': 'failed', 'error': str(e)}
        logger.error(f"✗ Energy productivity processing failed: {e}")

    # 4. Process greenhouse gas emissions
    print_header("4/6 - Processing Greenhouse Gas Emissions Data")
    try:
        df_ghg = process_greenhouse_gas()
        results['greenhouse_gas'] = {
            'status': 'success',
            'rows': len(df_ghg),
            'countries': df_ghg['country'].nunique()
        }
        logger.info("✓ Greenhouse gas processing completed successfully")
    except Exception as e:
        results['greenhouse_gas'] = {'status': 'failed', 'error': str(e)}
        logger.error(f"✗ Greenhouse gas processing failed: {e}")

    # 5. Process life expectancy (target variable)
    print_header("5/6 - Processing Life Expectancy Data (TARGET VARIABLE)")
    try:
        df_life = process_life_expectancy(birth_only=True)
        results['life_expectancy'] = {
            'status': 'success',
            'rows': len(df_life),
            'countries': df_life['country'].nunique()
        }
        logger.info("✓ Life expectancy processing completed successfully")
    except Exception as e:
        results['life_expectancy'] = {'status': 'failed', 'error': str(e)}
        logger.error(f"✗ Life expectancy processing failed: {e}")

    # 6. Process environmental cities (optional)
    if not skip_cities:
        print_header("6/6 - Processing Environmental Cities Data")
        try:
            df_cities = process_env_cities()
            results['environmental_cities'] = {
                'status': 'success',
                'rows': len(df_cities),
                'cities': df_cities['city'].nunique(),
                'countries': df_cities['country'].nunique()
            }
            logger.info("✓ Environmental cities processing completed successfully")
        except Exception as e:
            results['environmental_cities'] = {'status': 'failed', 'error': str(e)}
            logger.error(f"✗ Environmental cities processing failed: {e}")
    else:
        results['environmental_cities'] = {'status': 'skipped'}
        logger.info("⊘ Environmental cities processing skipped")

    # Summary
    end_time = datetime.now()
    duration = end_time - start_time

    print_header("PROCESSING SUMMARY")

    success_count = sum(1 for r in results.values() if r['status'] == 'success')
    failed_count = sum(1 for r in results.values() if r['status'] == 'failed')
    skipped_count = sum(1 for r in results.values() if r['status'] == 'skipped')

    logger.info(f"Total datasets processed: {len(results)}")
    logger.info(f"  ✓ Successful: {success_count}")
    logger.info(f"  ✗ Failed: {failed_count}")
    logger.info(f"  ⊘ Skipped: {skipped_count}")
    logger.info(f"Total processing time: {duration}")

    # Detailed results
    print("\nDetailed Results:")
    print("-" * 80)
    for dataset_name, result in results.items():
        status_symbol = {
            'success': '✓',
            'failed': '✗',
            'skipped': '⊘'
        }[result['status']]

        print(f"{status_symbol} {dataset_name.replace('_', ' ').title()}: {result['status'].upper()}")

        if result['status'] == 'success':
            print(f"    Rows: {result['rows']}")
            if 'countries' in result:
                print(f"    Countries: {result['countries']}")
            if 'cities' in result:
                print(f"    Cities: {result['cities']}")
        elif result['status'] == 'failed':
            print(f"    Error: {result['error']}")

    print("-" * 80)

    # File locations
    project_root = Path(__file__).parent.parent
    print("\nProcessed files saved to:")
    print(f"  Country-level: {project_root}/datasets/processed/country/")
    if not skip_cities:
        print(f"  City-level: {project_root}/datasets/processed/city/")
    print(f"  Metadata & quality reports: {project_root}/datasets/processed/metadata/")

    print("\n" + "=" * 80)
    logger.info("All processing complete!")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Process all Eurostat environmental datasets for life expectancy prediction.'
    )
    parser.add_argument(
        '--skip-cities',
        action='store_true',
        help='Skip processing city-level environmental data (which is very sparse)'
    )

    args = parser.parse_args()

    results = process_all_datasets(skip_cities=args.skip_cities)

    # Exit with error code if any processing failed
    failed = any(r['status'] == 'failed' for r in results.values())
    sys.exit(1 if failed else 0)
