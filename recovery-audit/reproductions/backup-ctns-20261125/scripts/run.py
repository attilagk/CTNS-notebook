import argparse
import csv
import hashlib
import json
import os
import shutil
import stat
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from compare import inline, records, sha

BATCH = Path(__file__).resolve().parents[1]
REPO = BATCH.parents[2]
PROJECT = REPO.parent
BACKUP = Path('/home/attila/CTNS~')
CONDA = Path('/home/attila/miniconda3')
WORKTREES = Path('/tmp/ctns-backup-branches-20261125/worktrees')
SCRIPTS = BATCH / 'scripts'

def dump(dst, data):
    dst.write_text(json.dumps(data, indent=2) + '\n')

def git(cwd, *args):
    return subprocess.check_output(['git', '-C', str(cwd), *args], text=True).strip()

def files(root):
    for directory, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ('__pycache__', '.ipynb_checkpoints') and not d.startswith('.')]
        for name in sorted(names):
            p = Path(directory) / name
            if not name.startswith('.') and p.is_file() and not p.is_symlink():
                yield p

def probe_input_hashes(run, layers):
    seen = set()
    result = []
    trace = run / 'file-access.jsonl'
    if trace.is_file():
        for line in trace.read_text().splitlines():
            path, mode = json.loads(line)
            p = Path(path)
            if mode == 'write':
                seen.add(p)
                continue
            if p in seen:
                continue
            for rel, lowers in layers.items():
                base = PROJECT / rel
                if not p.is_relative_to(base):
                    continue
                relative = p.relative_to(base)
                for lower in reversed(lowers):
                    original = lower / relative
                    if original.is_file():
                        result.append({'path': str(p), 'source': str(original), 'sha256': sha(original),
                                       'bytes': original.stat().st_size})
                        break
                break
    return result

def execution_plan(record, args):
    notebook = Path(record['notebook'])
    environment = record['environment']
    date = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = BATCH / 'runs' / notebook.stem / date
    run.mkdir(parents=True)
    worktree = WORKTREES / record['branch']
    revision = git(worktree, 'rev-parse', 'HEAD')
    if git(worktree, 'branch', '--show-current') != record['branch']:
        raise RuntimeError(f'Worktree is on the wrong branch for {notebook}')
    manifest = {**record, 'repo': str(REPO), 'created_at': date, 'revision': revision,
                'dirty_paths_at_batch_start': args.dirty, 'cell_timeout': args.cell_timeout,
                'run_contract': 'Compare fresh file exports and backup notebook displays. Retain partial evidence.',
                'target_document_sha256': sha(REPO / 'recovery-audit/target-artifacts/target-artifacts.md')}
    snapshot = run / 'source.ipynb'
    snapshot.write_bytes((REPO / notebook).read_bytes())
    if subprocess.check_output(['git', '-C', str(worktree), 'show', f'{revision}:{notebook}']) != snapshot.read_bytes():
        raise RuntimeError(f'Canonical source is different from the selected branch revision: {notebook}')
    depdir = BATCH / 'dependencies'
    exec_py = CONDA / ('bin/python' if environment in ('base','r') else f'envs/{environment}/bin/python')
    if args.legacy311 and environment == 'old-base':
        exec_py = depdir / 'compat311/bin/python'
    manifest['execution_fixes'] = (json.loads((SCRIPTS/'execution-fixes.json').read_text()).get(notebook.stem, [])
                                   if args.apply_fixes else [])
    r_kernel = BATCH / 'dependencies/r-kernel.json'
    if args.replay_backup:
        replay = json.loads((SCRIPTS/'r-backup-replay.json').read_text()).get(notebook.stem)
        if replay is None:
            raise ValueError(f'No backup-derived replay for {notebook}')
        manifest['backup_replay'] = replay
    manifest['interpreter'] = str(exec_py)
    manifest['source_sha256'] = sha(snapshot)
    manifest['helper_sha256'] = {str(p): sha(p) for p in REPO.joinpath('src').glob('*.py')}
    external = Path('/home/attila/src/attila_utils.py')
    manifest['helper_sha256'][str(external)] = sha(external)
    manifest['historical_environment_reconstructed'] = environment != 'base'
    if environment == 'r' and not r_kernel.exists():
        dump(run / 'manifest.json', manifest)
        dump(run / 'execution.json', {'status': 'blocked', 'type': 'NoRKernel',
                                      'message': 'An R runtime with IRkernel and the notebook packages is unavailable.'})
        return run, manifest, None
    kernel_dir = run / 'kernels/ctns'
    kernel_dir.mkdir(parents=True)
    if environment == 'r':
        shutil.copyfile(r_kernel, kernel_dir / 'kernel.json')
    else:
        dump(kernel_dir / 'kernel.json', {'argv': [str(exec_py), '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                         'display_name': environment, 'language': 'python'})
    roots = [Path('resources'), Path('results'), Path('notebooks') / notebook.parent]
    layers = {}
    command = ['bwrap', '--die-with-parent', '--unshare-pid', '--unshare-net', '--dev-bind', '/dev', '/dev',
               '--proc', '/proc', '--tmpfs', '/tmp']
    for item in Path('/').iterdir():
        if item.name in ('dev', 'proc', 'tmp', 'Users'):
            continue
        if item.is_symlink():
            command.extend(['--symlink', os.readlink(item), str(item)])
        elif item.is_dir():
            command.extend(['--ro-bind', str(item), str(item)])
    command.extend(['--bind', str(run), str(run)])
    upper = run / 'artifacts'
    manifest['overlay_layers_low_to_high'] = {}
    for rel in roots:
        target = PROJECT / rel
        local = target if target.is_dir() else None
        backup = BACKUP / rel if (BACKUP / rel).is_dir() else None
        lowers = [p for p in ((backup, local) if rel.parts[0] == 'notebooks' else (local, backup)) if p]
        if not lowers:
            raise RuntimeError(f'No usable lower layer: {rel}')
        layers[rel] = lowers
        manifest['overlay_layers_low_to_high'][str(rel)] = list(map(str, lowers))
        dst, scratch = upper / rel, run / 'overlay-work' / rel
        for p in (dst, scratch):
            p.mkdir(parents=True)
        for p in lowers:
            command.extend(['--overlay-src', str(p)])
        command.extend(['--overlay', str(dst), str(scratch), str(target)])
    for d in ('home', 'tmp', 'matplotlib', 'pytensor', 'runtime'):
        (run / d).mkdir()
    desktop = upper / 'desktop'
    desktop.mkdir()
    command += ['--symlink', str(desktop), str(run / 'home/Desktop'),
                '--symlink', str(PROJECT), str(run / 'home/CTNS'),
                '--dir', '/Users/jonesa7', '--symlink', str(PROJECT), '/Users/jonesa7/CTNS',
                '--symlink', str(desktop), '/Users/jonesa7/Desktop']
    depdir = BATCH / 'dependencies'
    pythonpath = [REPO / 'src', Path('/home/attila/src'), depdir / 'converted', depdir]
    if environment in ('old-base', 'bayes') and not (args.legacy311 and environment == 'old-base'):
        pythonpath += [depdir / d for d in ('py312', 'downloaded-py312', 'legacy-py312')]
    if args.apply_fixes and notebook.stem in ('2024-02-14-cell-bayes','2024-01-21-cell-bayes-assays-dim','2023-09-26-cell-bayes-assays'):
        pythonpath.insert(0, depdir / 'bayes-compat')
        manifest['plotting_compatibility'] = 'Seaborn 0.12.2 for the historical stacked bar plotting API'
    legacy_sigmoid = notebook.stem in ('2023-09-13-cell-based-assays-bayes','2023-09-26-cell-bayes-assays')
    assay_diagnostics = notebook.stem in ('2024-01-21-cell-bayes-assays-dim','2023-09-26-cell-bayes-assays')
    if args.apply_fixes and (legacy_sigmoid or assay_diagnostics):
        helper = REPO / 'src/cellbayesassay.py'
        patched = helper.read_text()
        changes = []
        if legacy_sigmoid:
            old = 'pm.HalfStudentT("σ", 10, 20)'
            assert patched.count(old) == 1
            patched = patched.replace(old, 'pm.HalfStudentT("σ", nu=10, sigma=20.0)')
            changes.append('Represent the existing HalfStudentT scale as a float. With integer scale 20 the PyMC log-density evaluated to NaN. Float scale 20.0 matches the SciPy half-t reference.')
            manifest['record_new_fits'] = True
        if assay_diagnostics:
            old = "    df.columns = var_names\n    if isinstance(idatadf, pd.DataFrame):"
            assert patched.count(old) == 1
            patched = patched.replace(old, "    if isinstance(idatadf, pd.Series):\n        df.columns = var_names\n    if isinstance(idatadf, pd.DataFrame):")
            changes.append('Preserve treatment and parameter diagnostic columns. Use flat labels for a Series.')
        helper_dir = run / 'compatible-helpers'
        helper_dir.mkdir()
        dst = helper_dir / helper.name
        dst.write_text(patched)
        pythonpath.insert(0, helper_dir)
        manifest['helper_compatibility'] = {'file':str(dst), 'sha256':sha(dst), 'changes':changes}
    env = dict(PATH=f'{exec_py.parent}:{depdir}/bin:/usr/local/bin:/usr/bin:/bin', HOME=str(run/'home'),
               PYTHONPATH=os.pathsep.join(map(str, pythonpath)), PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(run / 'matplotlib'),
               PYTENSOR_FLAGS=f'compiledir={run / "pytensor"}', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', TMPDIR=str(run / 'tmp'),
               JUPYTER_RUNTIME_DIR=str(run / 'runtime'), SEABORN_DATA=str(depdir / 'seaborn-data'), CTNS_OPEN_LOG=str(run / 'file-access.jsonl'),
               CTNS_HISTORICAL_PROXIMITY=str(depdir/'historical-proximity'), CTNS_AUDIT_ROOTS=os.pathsep.join(str(PROJECT / p) + '/' for p in roots))
    if args.legacy311:
        manifest['compatibility_environment'] = 'isolated Python 3.11 historical library versions (package list in run)'
    cytoscape = args.cytoscape and notebook.stem == '2021-10-18-py4cytoscape'
    if cytoscape:
        patched_client = depdir / 'cytoscape-compat/py4cytoscape/py4cytoscape_utils.py'
        if patched_client.is_file():
            env['PYTHONPATH'] = str(patched_client.parent.parent) + os.pathsep + env['PYTHONPATH']
            manifest['cytoscape_client_compatibility'] = {'file':str(patched_client), 'sha256':sha(patched_client),
                'networks_sha256':sha(patched_client.with_name('networks.py')),
                'change':'Index existing edge identifiers once. Explicitly create and select a network view when automatic view creation has not supplied one, before applying the original style and layout.'}
        manifest['cytoscape_service'] = 'Local Cytoscape in the same loopback-only namespace as the kernel'
        env['CTNS_XVFB'] = str(depdir/'xvfb')
        env['JAVA_HOME'] = str(depdir/'java11') if (depdir/'java11/bin/java').exists() else '/usr/lib/jvm/java-21-openjdk-amd64'
    if environment == 'r':
        env.update(json.loads((depdir / 'r-environment.json').read_text()))
    (run / 'environment.json').write_text(json.dumps(env, indent=2) + '\n')
    dump(run / 'manifest.json', manifest)
    command += ['--clearenv']
    for key, val in env.items():
        command += ['--setenv', key, val]
    command += ['--']
    if cytoscape:
        command += ['/bin/bash', str(SCRIPTS/'start-cytoscape.sh'), str(run)]
    command += [str(exec_py), str(SCRIPTS / 'kernel_run.py'), str(run)]
    return run, manifest, (command, layers)

def one(record, args):
    name = record['notebook']
    run, manifest, plan = execution_plan(record, args)
    print(f'START {name} {run}', flush=True)
    if not plan:
        print(f'BLOCKED {name} no R kernel', flush=True)
        return
    command, layers = plan
    with (run / 'execution.log').open('w') as log:
        try:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.run_timeout)
        except subprocess.TimeoutExpired:
            dump(run/'execution.json', {'status': 'timeout', 'message': f'Run exceeded {args.run_timeout} seconds.'})
        else:
            if result.returncode:
                dump(run/'execution.json', {'status': 'launcher error', 'message': log.name, 'exit_code': result.returncode})
    exec_status = json.loads((run / 'execution.json').read_text())
    upper = run / 'artifacts'
    generated = [(p.relative_to(upper), p) for p in files(upper)]
    comparison = list(records(run, BACKUP, generated))
    fingerprints = probe_input_hashes(run, layers)
    dump(run / 'observed-inputs.json', fingerprints)
    new = run / 'executed.ipynb'
    old = Path(record['backup_notebook']) if record['backup_notebook'] else None
    if new.is_file() and old and record['backup_code_matches'] and exec_status['status'] == 'complete':
        fresh, saved = [json.loads(p.read_text()) for p in (new, old)]
        if len(fresh['cells']) == len(saved['cells']):
            for row in inline(fresh, saved):
                row.update(file=str(new), reference=str(old))
                comparison.append(row)
    dump(run / 'comparison.json', comparison)
    work = run / 'overlay-work'
    for root, dirs, _ in os.walk(work):
        for d in dirs:
            p = Path(root) / d
            p.chmod(p.stat().st_mode | stat.S_IRWXU)
    shutil.rmtree(work)
    print(f'FINISH {name} {exec_status["status"]} {len(generated)} files {len(comparison)} comparisons', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='*')
    parser.add_argument('--kind', choices=['all', 'deterministic', 'bayes', 'r'], default='all')
    parser.add_argument('--legacy311', action='store_true')
    parser.add_argument('--apply-fixes', action='store_true')
    parser.add_argument('--replay-backup', action='store_true')
    parser.add_argument('--cytoscape', action='store_true')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--cell-timeout', type=int, default=600)
    parser.add_argument('--run-timeout', type=int, default=3600)
    args = parser.parse_args()
    args.dirty = git(REPO, 'status', '--short', '--untracked-files=no').splitlines()
    candidates = json.loads((BATCH / 'scope.json').read_text())
    selection = [r for r in candidates if r['status']=='remaining'
                 and (not args.names or Path(r['notebook']).stem in args.names)
                 and (args.kind=='all' or args.kind==r['environment']
                      or args.kind=='deterministic' and r['environment'] in ('old-base','base'))]
    if not selection:
        parser.error('No matching pending notebook.')
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [(x['notebook'], executor.submit(one, x, args)) for x in selection]
        for name, future in futures:
            try:
                future.result()
            except Exception as error:
                print(f'RUNNER ERROR {name}: {type(error).__name__}: {error}', flush=True)
