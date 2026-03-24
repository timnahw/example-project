# ------------------------------------------------------------------------------
# Produces Figure 2 from Opler et al. (1999)
# ------------------------------------------------------------------------------

import pickle
import pandas as pd
import numpy as np
from plotnine import ggplot, aes, geom_line, labs, scale_x_continuous
from utils import read_config, setup_logging
from theme_trr import theme_trr

log = setup_logging()
global_cfg = read_config('config/global_cfg.yaml')


def main():
    log.info("Reading cash holdings sample...")
    df = pd.read_parquet('data/generated/cash_sample.parquet')

    log.info("Building Figure 2...")
    fig2_small, fig2_large = make_fig2(df)

    results = {
        'fig2_small': fig2_small,
        'fig2_large': fig2_large,
    }

    out_path = 'output/cash_results.pickle'
    with open(out_path, 'wb') as f:
        pickle.dump(results, f)
    log.info(f"Results saved to '{out_path}'.")


def make_fig2(df):
    # Small firms: $90-110M real assets
    small = (df.query('at_real >= 90 & at_real <= 110')
               .groupby('fyear')['cash_ratio']
               .median()
               .reset_index())

    # Large firms: $900M-$1.1B real assets
    large = (df.query('at_real >= 900 & at_real <= 1100')
               .groupby('fyear')['cash_ratio']
               .median()
               .reset_index())

    log.info(f"Small firm sample: {len(small)} years of data.")
    log.info(f"Large firm sample: {len(large)} years of data.")

    x_breaks = list(range(1950, 1995, 4))

    fig_small = (
        ggplot(small, aes(x='fyear', y='cash_ratio')) +
        geom_line(color='#1B8A8F') +
        scale_x_continuous(breaks=x_breaks) +
        labs(
            x='Fiscal Year',
            y='Median Cash-to-Assets',
            title='Small Firms (Real Assets $90-110M)'
        ) +
        theme_trr(axis_y_horizontal=False)
    ).draw()

    fig_large = (
        ggplot(large, aes(x='fyear', y='cash_ratio')) +
        geom_line(color='#1B8A8F') +
        scale_x_continuous(breaks=x_breaks) +
        labs(
            x='Fiscal Year',
            y='Median Cash-to-Assets',
            title='Large Firms (Real Assets $900M-$1.1B)'
        ) +
        theme_trr(axis_y_horizontal=False)
    ).draw()

    return fig_small, fig_large


if __name__ == '__main__':
    main()