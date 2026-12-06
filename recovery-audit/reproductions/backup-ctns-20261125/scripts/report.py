import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from compare import inline

BATCH = Path(__file__).resolve().parents[1]
BACKUP = Path('/home/attila/CTNS~')
MATCH = {'identical bytes', 'identical pixels', 'identical rendered PDF', 'identical display',
         'table values match', 'workbook values match'}
UNPAIRED = {'no backup counterpart', 'no counterpart'}

def load(p, fallback=None):
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback

def csv_output(path, records):
    if not records:
        return
    keys = list(dict.fromkeys(key for row in records for key in row))
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)

def failure(ex):
    s = re.sub(r'\x1b\[[\d;]*m', '', ex.get('message',''))
    lines = [l.strip() for l in s.splitlines() if l.strip()]
    for line in reversed(lines):
        if re.match(r'^(?:\w+(?:Error|Exception):|Error in )', line):
            return line[:500]
    return lines[-1][:500] if lines else ''

def audits(stem):
    folder = BATCH / 'runs' / stem
    for run in sorted(folder.glob('*')):
        ex = load(run / 'execution.json', {'status':'running'})
        yield run, ex

def read_comparisons(run, scope, ex):
    source = [row for row in load(run/'comparison.json', [])
              if 'mime' not in row and '.log' not in Path(row['artifact']).name]
    current = run / 'executed.ipynb'
    saved = scope['backup_notebook']
    if current.is_file() and saved and scope['backup_code_matches'] and (ex['status']!='partial replay' or 'rank-aggregation' in scope['notebook']):
        a, b = load(current), load(Path(saved))
        if a and b and len(a['cells']) == len(b['cells']):
            for row in inline(a, b):
                if ex['status'] != 'complete' and row['verdict']=='reference output absent from rerun':
                    continue
                row.update(file=str(current), reference=saved)
                source.append(row)
    return source

def analysis_notes(run):
    path = run / 'executed.ipynb'
    data = load(path, {})
    notes = []
    if not data:
        return ''
    for cell in data.get('cells', []):
        for out in cell.get('outputs', []):
            if out.get('output_type') != 'stream':
                continue
            text = ''.join(out.get('text',''))
            notes.extend(line.strip() for line in text.splitlines() if line.startswith('Posterior curve unavailable:'))
            if 'ConvergenceWarning' in text and 'Convergence warnings recorded' not in notes:
                notes.append('Convergence warnings recorded')
    return '. '.join(dict.fromkeys(notes))


def r_caches(manifest, run, ex):
    # The PyMC-era notebooks sometimes select a branch that reads their original fits.
    path = run / 'executed.ipynb'
    if not path.is_file() or manifest.get('environment')!='bayes':
        return ''
    data = load(path, {})
    text = '\n'.join(''.join(out.get('text',''))
                     for cell in data.get('cells',[]) for out in cell.get('outputs',[])
                     if out.get('output_type')=='stream')
    observed = load(run / 'observed-inputs.json', [])
    cache = any(x['source'].startswith(str(BACKUP)) and x['source'].endswith('.nc') for x in observed)
    wording = 'backup posterior or inference-data reads detected' if cache else ''
    if re.search(r'read from netcdf', text, flags=re.I):
        wording = 'reported loading historical NetCDF fits'
    if re.search(r'Initializing NUTS|Sampling [0-9]+ chains|divergences after tuning', text):
        wording = f'{wording}. Fresh sampling attempted'.lstrip('. ')
    if wording:
        wording += '. Historical fit identity and inference quality require independent review.'
    return wording

def main():
    statuses, artifacts, attempts, historical = [], [], [], []
    scope = load(BATCH/'scope.json')
    for entry in scope:
        notebook = entry['notebook']
        dir_name = Path(notebook).parent
        stem = Path(notebook).stem
        runs = list(audits(stem))
        finished = [(p,x) for p,x in runs if x['status'] == 'complete' and (p/'comparison.json').exists()]
        partial = [(p,x) for p,x in runs if x['status'] == 'partial replay' and (p/'comparison.json').exists()]
        complete_attempts = [(p,x) for p,x in runs if x['status']!='running']
        if finished or partial:
            run, ex = (finished or partial)[-1]
        elif complete_attempts:
            run, ex = max(complete_attempts,
                          key=lambda item: (item[1].get('last_completed_cell_index', -1), item[0].name))
        else:
            run, ex = (runs or [(None, {'status':'unattempted'})])[-1]
        manifest = load(run/'manifest.json', {}) if run else {}
        selection = read_comparisons(run, entry, ex) if run else []
        dispositions = Counter(row['verdict'] for row in selection)
        matched = sum(dispositions[k] for k in MATCH)
        unpaired = sum(dispositions[k] for k in UNPAIRED)
        reviewed = len(selection) - unpaired
        unresolved = reviewed - matched
        rep = ('prior reproduction' if entry['status']=='prior reproduction' else
               'execution incomplete' if ex['status']!='complete' else
               'no backup counterpart assessed' if not reviewed else
               'all compared evidence matches' if not unresolved and not unpaired else
               'matches with unpaired evidence' if not unresolved else
               'differences need review')
        if entry['status']=='prior reproduction':
            ex = {'status':'excluded'}
        for attempt, status in runs:
            attempts.append(dict(notebook=notebook, run=str(attempt), execution=status['status'],
                                 selected=attempt==run, failure=failure(status)))
        outputs = [r for r in entry['paths'] if r['role']=='expected export']
        actual_paths = {r['artifact'] for r in selection if 'mime' not in r}
        rec = dict(notebook=notebook, execution=ex['status'], comparison=rep, evidence_rows=len(selection),
                   matching=matched, different_or_unverified=unresolved, unpaired=unpaired,
                   fresh_files=len(actual_paths), file_counterparts=sum(bool(r['reference']) for r in selection if 'mime' not in r),
                   backup_notebook=entry['backup_notebook'], recorded_export_paths=len(outputs),
                   run=run.relative_to(BATCH).as_posix() if run else '',
                   interpreter=manifest.get('interpreter',''), netcdf_or_sampling=r_caches(manifest,run,ex) if run else '',
                   execution_fixes=len(manifest.get('execution_fixes',[])), analysis_notes=analysis_notes(run) if run else '', failure=failure(ex))
        statuses.append(rec)
        for row in selection:
            details = {k:v for k,v in row.items() if k not in ('artifact','file','reference','verdict','sha256','reference_sha256')}
            artifacts.append(dict(notebook=notebook, execution=ex['status'],
                                  artifact=row['artifact'], comparison=row['verdict'], path=row['file'], reference=row['reference'],
                                  sha256=row.get('sha256',''), reference_sha256=row.get('reference_sha256',''),
                                  details=json.dumps(details, ensure_ascii=False)))
        if entry['status']=='prior reproduction':
            continue
        paired = {row['reference'] for row in selection if row['reference'] and 'mime' not in row}
        recorded = {r['backup'] for r in outputs}
        for side in ('notebooks','results'):
            directory = BACKUP / side / dir_name
            for path in sorted(directory.rglob('*')) if directory.is_dir() else ():
                relative=path.relative_to(directory)
                if not path.is_file() or any(part.startswith(('.', '~$')) for part in relative.parts):
                    continue
                if path.suffix.lower() not in {'.png','.pdf','.svg','.tiff','.jpg','.jpeg','.csv','.tsv','.xlsx','.xls','.nc','.pkl','.rds','.sif','.txt','.bib','.parquet','.dat','.rdata'}:
                    continue
                key=str(path)
                # Only the notebook-specific analysis example shares an unrelated directory.
                if stem != dir_name.name and key not in paired and key not in recorded:
                    continue
                classification = 'paired' if key in paired else 'recorded path, no fresh counterpart' if key in recorded else 'unassigned backup file'
                historical.append(dict(notebook=notebook, backup=key, bytes=path.stat().st_size, classification=classification))
    csv_output(BATCH/'notebook-status.csv', statuses)
    csv_output(BATCH/'artifact-comparisons.csv', artifacts)
    csv_output(BATCH/'attempts.csv', attempts)
    csv_output(BATCH/'backup-file-inventory.csv', historical)
    facts = dict(execution=Counter(r['execution'] for r in statuses),
                 reference=Counter(r['comparison'] for r in statuses),
                 artifact_evidence=Counter(r['comparison'] for r in artifacts),
                 paired_generated_files=sum(1 for r in artifacts if r['reference'] and r['sha256']),
                 verified_generated_file_matches=sum(1 for r in artifacts if r['sha256'] and r['comparison'] in MATCH),
                 generated_files=sum(r['fresh_files'] for r in statuses),
                 active_attempts=[r['notebook'] for r in attempts if r['execution']=='running'])
    (BATCH/'summary.json').write_text(json.dumps(facts,indent=2)+'\n')
    out = ['# CTNS backup reproduction', '',
           f"Updated {datetime.now(timezone.utc).isoformat(timespec='seconds')}. Backup is `{BACKUP}`.", '',
           f"The batch includes **{len(statuses)-facts['execution']['excluded']} remaining notebooks**. "
           f"The **{facts['execution']['excluded']} prior study reproductions** were excluded. "
           'The previous focused sigmoid-4 run was preserved and a full cell-assay run was attempted independently.', '',
           '| Execution | Notebooks |', '|---|---:|',
           *[f'| {k} | {v} |' for k,v in sorted(facts['execution'].items())], '',
           '| Backup comparison | Notebooks |', '|---|---:|',
           *[f'| {k} | {v} |' for k,v in sorted(facts['reference'].items()) if k != 'prior reproduction'], '',
           f"The selected attempts produced **{facts['generated_files']} files**. "
           f"**{facts['paired_generated_files']}** had a backup counterpart, and "
           f"**{facts['verified_generated_file_matches']}** matched by checksum, rendered pixels, or table values. "
           'Inline evidence is counted separately in the CSV.', '',
           '- [Notebook status](notebook-status.csv) lists the selected run, verdict, and exact execution blocker.',
           '- [Artifact comparisons](artifact-comparisons.csv) lists the new and backup paths, hashes, and comparison details.',
           '- [Backup file inventory](backup-file-inventory.csv) includes unassigned historical files and files intended as inputs.',
           '- [Run attempts](attempts.csv) records earlier attempts and failed retries.',
           '- [Dependency inventory](scope.json) identifies notebook source and expected input/output paths from the existing audit.',
           '- [Dependency setup](DEPENDENCIES.md) records the compatibility environments and upstream sources.', '',
           'Runs used read-only backup layers with project fallbacks. A copy-on-write layer retained new writes under each run’s `artifacts/` directory. '
           'Run-level manifests and logs record the source revision, dependencies and execution-only fixes. '
           'The historical environments were reconstructed with installed Conda environments or an isolated compatibility interpreter. No canonical notebook was replaced.', '',
           'Table comparisons check corresponding cells at a relative tolerance of 1e-8 and absolute tolerance of 1e-10. '
           'Differing rendered figures retain their pixel metrics for review. A visual mismatch may reflect plotting versions or a substantive result difference. '
           'Saved inline tables cover the displayed cells only. Historical NetCDF fits loaded by the source notebooks need independent model-identity and inference review.', '',
           '## Execution blockers', '',
           '| Notebook | Failure |', '|---|---|']
    for r in statuses:
        if r['execution'] in ('excluded','complete'):
            continue
        reason = r['failure'].replace('|','\\|').replace('\n',' ')
        out.append(f"| [{Path(r['notebook']).stem}]({r['run'] or 'notebook-status.csv'}) | {reason or r['execution']} |")
    gaps = [r for r in statuses if 'Posterior curve unavailable:' in r['analysis_notes']]
    if gaps:
        out.extend(['', 'The following posterior-curve requests had no corresponding historical fit. The artifact inventory lists the figures that were produced.', ''])
        for r in gaps:
            out.append(f"- `{Path(r['notebook']).stem}` — {r['analysis_notes']}")
    if (BATCH/'fresh-fit-diagnostics.csv').exists():
        out.extend(['', '[Fresh fit diagnostics](fresh-fit-diagnostics.csv) covers the new posterior draws. '
                    'Fit diagnostics are tracked separately from checkout and export results.'])
    if ((BATCH/'rank-full-started.txt').exists() and not (BATCH/'rank-full-finished.txt').exists()
            and any('2021-12-31-rank-aggregation' in n for n in facts['active_attempts'])):
        out.extend(['', 'The long rank-aggregation run was launched separately. See [its log](rank-full-run.log).'])
    (BATCH/'REPORT.md').write_text('\n'.join(out)+'\n')
    print(json.dumps(facts, indent=2))

if __name__=='__main__':
    main()
