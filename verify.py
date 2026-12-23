"""Check published benchmarks and physical bounds after running main.py."""
from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
def read(name, count):
    table = pd.read_csv(root / 'results' / (name + '.csv'))
    assert len(table) == count and not table.isna().any().any()
    return table

assert len(pd.read_csv(root / 'data/synthetic.csv')) == 25920
read('experiment_timeseries', 2592)
read('experiment_results', 9)
grid = read('experiment_3_2_results', 144)
assert grid.groupby('mode').success.sum().to_dict() == dict(baseline=29, threshold=36, predictive=38)
for table in [grid, read('experiment_3_3_results', 34)]:
    assert table.final_soc.between(10, 100).all()
    assert (table.limited_h <= table.runtime_h + 1e-7).all()
    assert table.served_pct.between(0, 100.00001).all()
scores = read('experiment_3_4_metrics', 2)
np.testing.assert_allclose(scores.MAE, [8.13238, 11.24969], atol=0.0001)
assert all((root / f'figures/fig_3_{i}.png').stat().st_size > 10000 for i in range(1,18))
print('All checks passed')
