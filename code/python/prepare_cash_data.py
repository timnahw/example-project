# ------------------------------------------------------------------------------
# Prepares cash holdings sample following Opler et al. (1999)
# ------------------------------------------------------------------------------

import pandas as pd
import numpy as np
from utils import read_config, setup_logging

log = setup_logging()
global_cfg = read_config('config/global_cfg.yaml')

def main():
    log.info("Loading Compustat data...")
    df = pd.read_parquet(global_cfg['cstat_us_parquet_file'])

    log.info("Loading and preparing CPI data...")
    cpi = prepare_cpi('data/external/cpi_annual.csv')

    log.info("Preparing cash holdings sample...")
    smp = prepare_sample(df, cpi)

    out_path = 'data/generated/cash_sample.parquet'
    smp.to_parquet(out_path, index=False)
    log.info(f"Sample saved to '{out_path}': {len(smp):,} rows, "
             f"{smp['fyear'].min():.0f}-{smp['fyear'].max():.0f}, "
             f"{smp['gvkey'].nunique():,} unique firms.")


def prepare_cpi(path):
    cpi = pd.read_csv(path)
    # Column is called observation_date in the FRED download
    cpi['year'] = pd.to_datetime(cpi['observation_date']).dt.year
    # Annual average CPI
    cpi = cpi.groupby('year')['CPIAUCNS'].mean().reset_index()
    # Deflator: multiply assets by this to get 1994 dollars
    cpi_1994 = cpi.loc[cpi['year'] == 1994, 'CPIAUCNS'].values[0]
    cpi['cpi_deflator'] = cpi_1994 / cpi['CPIAUCNS']
    return cpi[['year', 'cpi_deflator']]


def prepare_sample(df, cpi):
    # Convert to numeric
    df['fyear'] = pd.to_numeric(df['fyear'], errors='coerce')
    df['at'] = pd.to_numeric(df['at'], errors='coerce')
    df['che'] = pd.to_numeric(df['che'], errors='coerce')
    df['sich'] = pd.to_numeric(df['sich'], errors='coerce')

    # Merge CPI
    df = df.merge(cpi, left_on='fyear', right_on='year', how='left')

    # Real assets in 1994 dollars (millions)
    df['at_real'] = df['at'] * df['cpi_deflator']

    # Cash ratio: che / (at - che)
    df['cash_ratio'] = df['che'] / (df['at'] - df['che'])

    # Sample filters
    df = df.query(
        'fyear >= 1950 & fyear <= 1994'
        '& indfmt == "INDL"'
        '& fic == "USA"'
        '& at > 0'
        '& che >= 0'
        '& at > che'
    )

    # Exclude financials (SIC 6000-6999) and utilities (SIC 4900-4999)
    df['sic'] = df['sich'].fillna(0).astype(int)
    df = df[~df['sic'].between(6000, 6999)]
    df = df[~df['sic'].between(4900, 4999)]

    return df[['gvkey', 'fyear', 'at', 'at_real', 'che', 'cash_ratio', 'sic']]


if __name__ == '__main__':
    main()