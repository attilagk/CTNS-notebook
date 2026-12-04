import importlib
import importlib.metadata
import json
import os
import sys
import traceback
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

run = Path(sys.argv[1])
manifest = json.loads((run / 'manifest.json').read_text())
cwd = Path(manifest['repo']) / Path(manifest['notebook']).parent
nb = nbformat.read(run / 'source.ipynb', as_version=4)
replay = manifest.get('backup_replay')
if replay:
    for i, cell in enumerate(nb.cells, 1):
        if cell.cell_type != 'code':
            continue
        if str(i) in replay['replacement_cells']:
            cell.source = replay['replacement_cells'][str(i)]
        elif i not in replay['keep']:
            cell.source = ''
for before, after, reason in manifest['execution_fixes']:
    patched = 0
    for cell in nb.cells:
        if cell.cell_type == 'code' and before in cell.source:
            patched += cell.source.count(before)
            cell.source = cell.source.replace(before, after)
    if not patched:
        raise ValueError(f'Execution fix did not match source: {reason}')
    print(f'Applied execution fix ({patched}): {reason}', flush=True)
for cell in nb.cells:
    if cell.cell_type == 'code':
        cell.outputs = []
        cell.execution_count = None
(run / 'python-packages.json').write_text(json.dumps({
    dist.metadata.get('Name', ''): dist.version for dist in importlib.metadata.distributions()
}, sort_keys=True, indent=2) + '\n')
missing = {}
origins = {}
for name in manifest['imports']:
    try:
        module = importlib.import_module(name)
        origins[name] = getattr(module, '__file__', None)
    except Exception as error:
        missing[name] = f'{type(error).__name__}: {error}'
(run / 'import-probe.json').write_text(json.dumps({'origins': origins, 'errors': missing}, indent=2) + '\n')
print(f'Interpreter {sys.executable}, cwd {cwd}, import probe errors {missing}', flush=True)
startup = r"""
import sys as _audit_sys, os as _audit_os, json as _audit_json
_audit_fd = _audit_os.open(_audit_os.environ['CTNS_OPEN_LOG'], _audit_os.O_WRONLY | _audit_os.O_CREAT | _audit_os.O_APPEND, 0o600)
_audit_roots = tuple(_audit_os.environ['CTNS_AUDIT_ROOTS'].split(_audit_os.pathsep))
_audit_seen = set()
def _audit_file_access(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = _audit_os.path.abspath(_audit_os.fsdecode(args[0]))
    if not path.startswith(_audit_roots) or path.endswith(('.pyc', '.so', '.lock')):
        return
    flags = args[2]
    kind = 'write' if flags & (_audit_os.O_WRONLY | _audit_os.O_RDWR | _audit_os.O_CREAT | _audit_os.O_TRUNC) else 'read'
    pair = (path, kind)
    if pair not in _audit_seen:
        _audit_seen.add(pair)
        _audit_os.write(_audit_fd, (_audit_json.dumps(list(pair)) + '\n').encode())
_audit_sys.addaudithook(_audit_file_access)
print('Fresh kernel Python', _audit_sys.executable)
"""
if manifest.get('record_new_fits'):
    fit_path = run / 'fresh-fits'
    fit_path.mkdir()
    startup += f"\n_ctns_fit_path = {str(fit_path)!r}\n"
    startup += r"""
import pymc as _ctns_pm
import arviz as _ctns_az
from pathlib import Path as _ctns_Path
import functools as _ctns_functools
_ctns_fit_path = _ctns_Path(_ctns_fit_path)
_ctns_native_sample = _ctns_pm.sample
_ctns_fit_index = 0
@_ctns_functools.wraps(_ctns_native_sample)
def _ctns_sample(*args, **kwargs):
    global _ctns_fit_index
    idata = _ctns_native_sample(*args, **kwargs)
    if isinstance(idata, _ctns_az.InferenceData):
        _ctns_fit_index += 1
        file = _ctns_fit_path / f'fit-{_ctns_fit_index:03d}.nc'
        idata.to_netcdf(file)
        stats = idata.sample_stats
        info = dict(file=str(file), chains=int(stats.sizes['chain']), draws=int(stats.sizes['draw']),
                    divergences=int(stats['diverging'].sum()) if 'diverging' in stats else None,
                    model=_ctns_pm.modelcontext(None).name,
                    variables=list(idata.posterior.data_vars),
                    seed=kwargs.get('random_seed'))
        file.with_suffix('.json').write_text(_audit_json.dumps(info, indent=2, default=str) + '\n')
    return idata
_ctns_pm.sample = _ctns_sample
"""
if manifest['language'] == 'python':
    nb.cells.insert(0, nbformat.v4.new_code_cell(startup))
spec = KernelSpecManager(kernel_dirs=[str(run / 'kernels')])
manager = KernelManager(kernel_name='ctns', kernel_spec_manager=spec)
executed = -1
def start(cell, cell_index):
    if cell.cell_type == 'code' and cell.source.strip():
        print(f"Running cell {cell_index if manifest['language'] == 'python' else cell_index + 1}", flush=True)

def complete(cell, cell_index, **kwargs):
    global executed
    executed = cell_index

client = NotebookClient(nb, km=manager, kernel_name='ctns', timeout=manifest['cell_timeout'],
                        allow_errors=False, record_timing=False, startup_timeout=90,
                        on_cell_start=start, on_cell_executed=complete)
try:
    client.execute(cwd=str(cwd))
except Exception as error:
    print(str(error), flush=True)
    msg = {'status': 'error', 'type': type(error).__name__, 'message': str(error)[-8000:],
           'last_completed_cell_index': executed}
else:
    msg = {'status': 'partial replay' if replay else 'complete', 'last_completed_cell_index': executed}
    if replay:
        msg['message'] = replay['limitation']
finally:
    if manifest['language'] == 'python':
        nb.cells.pop(0)
    nbformat.write(nb, run / 'executed.ipynb')
    (run / 'execution.json').write_text(json.dumps(msg, indent=2) + '\n')
