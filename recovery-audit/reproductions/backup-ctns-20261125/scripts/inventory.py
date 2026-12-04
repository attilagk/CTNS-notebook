import ast
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

batch = Path(__file__).resolve().parents[1]
repo = batch.parents[2]
project = repo.parent
backup = Path('/home/attila/CTNS~')
coverage = repo / 'recovery-audit'
done = {
    line[3:] for line in (coverage / 'target-artifacts/target-artifacts.md').read_text().splitlines()
    if line.startswith('## ')
}
inputs = defaultdict(set)
outputs = defaultdict(set)
for filename, target in [('input-inventory.csv', inputs), ('output-producers.csv', outputs)]:
    with (coverage / filename).open() as stream:
        for row in csv.DictReader(stream):
            p = row['resolved_path']
            if p and row['notebook']:
                target[row['notebook']].add(p)

def map_backup(path):
    path = Path(path)
    for root in (project, Path('/Users/jonesa7/CTNS'), Path('/home/attila/CTNS')):
        if path.is_relative_to(root):
            return backup / path.relative_to(root)
    return None

scope = []
for name in subprocess.check_output(['git', '-C', str(repo), 'ls-files', '*.ipynb'], text=True).splitlines():
    path = Path(name)
    if 'recovery-audit' in path.parts or '.ipynb_checkpoints' in path.parts:
        continue
    note = json.loads((repo / path).read_text())
    saved_path = backup / 'notebooks' / path
    saved_note = json.loads(saved_path.read_text()) if saved_path.is_file() else {}
    def code(nb):
        return [''.join(cell['source']) for cell in nb.get('cells', []) if cell['cell_type'] == 'code']
    language = note['metadata'].get('language_info', {}).get('name', 'python').lower()
    historical = note['metadata'].get('language_info', {}).get('version', '')
    declared_base = 'conda env:base' in note['metadata'].get('kernelspec', {}).get('display_name', '')
    source = '\n'.join(code(note))
    imports = set()
    if language == 'python':
        for line in source.splitlines():
            line = line.strip()
            if not line.startswith(('from ', 'import ')):
                continue
            try:
                node = ast.parse(line).body[0]
            except (SyntaxError, IndexError):
                continue
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
    env = ('r' if language == 'r' else 'base' if declared_base
           else 'bayes' if {'pymc', 'arviz', 'cellbayesassay'} & imports else 'old-base')
    io = []
    for role, paths in [('input', inputs[name]), ('expected export', outputs[name])]:
        for location in sorted(paths):
            candidate = map_backup(location)
            io.append(dict(role=role, expected=location, backup=str(candidate) if candidate else '',
                           available=bool(candidate and candidate.exists()),
                           local_available=Path(location).exists()))
    excluded = path.stem in done
    scope.append(dict(notebook=name, status='prior reproduction' if excluded else 'remaining',
                      branch=f'reproduce-backup-{path.stem}', environment=env, historical_version=historical,
                      language=language, backup_notebook=str(saved_path) if saved_note else '',
                      backup_code_matches=bool(saved_note and code(note) == code(saved_note)),
                      checked_input_count=sum(x['role']=='input' for x in io),
                      missing_from_both=sum(x['role']=='input' and not x['available'] and not x['local_available'] for x in io),
                      imports=sorted(imports), paths=io))
(batch / 'scope.json').write_text(json.dumps(scope, indent=2) + '\n')
with (batch / 'scope.csv').open('w', newline='') as stream:
    columns = [k for k in scope[0] if k not in ('imports', 'paths')]
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(scope)
(batch / 'branches.txt').write_text(''.join(x['branch'] + '\n' for x in scope if x['status']=='remaining'))
