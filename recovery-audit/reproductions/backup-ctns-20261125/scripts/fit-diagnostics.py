import csv
import json
from pathlib import Path

import arviz as az
import numpy as np

base = Path(__file__).resolve().parents[1]
rows = []
for metadata in sorted((base/'runs').glob('*/*/fresh-fits/fit-*.json')):
    info = json.loads(metadata.read_text())
    fit = Path(info['file'])
    row = {k: info[k] for k in ('file','chains','draws','divergences','seed')}
    try:
        data = az.from_netcdf(fit)
        diag = {'max_rhat': (az.rhat, np.max),
                'min_bulk_ess': (az.ess, np.min),
                'min_tail_ess': (lambda x: az.ess(x, method='tail'), np.min)}
        for name, (statistic, aggregate) in diag.items():
            ds = statistic(data)
            values = np.concatenate([arr.values.ravel() for arr in ds.data_vars.values()])
            finite = values[np.isfinite(values)]
            row[name] = float(aggregate(finite)) if finite.size else ''
            row[f'{name}_nonfinite'] = int(np.size(values) - finite.size)
        row['finite_log_likelihood'] = (all(np.isfinite(arr.values).all() for arr in data.log_likelihood.data_vars.values())
                                      if 'log_likelihood' in data.groups() else 'not recorded')
    except Exception as error:
        row['error'] = f'{type(error).__name__}: {error}'
    rows.append(row)
if rows:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (base/'fresh-fit-diagnostics.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Diagnostics written for {len(rows)} preserved fresh fits.')
