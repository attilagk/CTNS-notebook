import base64
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from PIL import Image

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def pixels(a, b):
    a, b = (Image.open(io.BytesIO(x)).convert('RGBA') for x in (a, b))
    dims = [a.size, b.size]
    if a.size == b.size and a.tobytes() == b.tobytes():
        return {'verdict': 'identical pixels', 'dimensions': dims}
    size = (360, 240)
    def grayscale(im):
        bg = Image.new('RGBA', im.size, 'white')
        bg.alpha_composite(im)
        return np.asarray(bg.convert('L').resize(size), dtype=float) / 255
    x, y = map(grayscale, (a, b))
    return {'verdict': 'visual differences', 'dimensions': dims,
            'normalized_rmse': round(float(np.sqrt(np.mean((x-y)**2))), 6),
            'changed_pixel_fraction_after_resize': round(float(np.mean(np.abs(x-y) > 0.03)), 6)}

def values(a, b):
    if len(a) != len(b) or [len(row) for row in a] != [len(row) for row in b]:
        return {'verdict': 'table shape differs', 'rows': [len(a), len(b)]}
    mismatches = 0
    max_delta = 0.0
    example = []
    for i, (ra, rb) in enumerate(zip(a, b, strict=True), 1):
        for j, (x, y) in enumerate(zip(ra, rb, strict=True), 1):
            if x == y:
                continue
            try:
                if any(isinstance(v, str) and re.fullmatch(r'[+-]?0\d+', v) for v in (x,y)):
                    raise ValueError('Preserve identifiers with leading zeros')
                nx, ny = float(x), float(y)
                same = math.isclose(nx, ny, rel_tol=1e-8, abs_tol=1e-10) or math.isnan(nx) and math.isnan(ny)
                if math.isfinite(nx) and math.isfinite(ny):
                    max_delta = max(max_delta, abs(nx - ny))
                if same:
                    continue
            except (TypeError, ValueError, OverflowError):
                pass
            mismatches += 1
            if len(example) < 8:
                example.append([i, j, str(x)[:90], str(y)[:90]])
    return {'verdict': 'table values match' if not mismatches else 'table values differ',
            'different_cells': mismatches, 'max_finite_delta': max_delta, 'examples': example}

def table(p):
    sep = '\t' if p.suffix.lower() in ('.tsv', '.tab') else ','
    with p.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.reader(stream, delimiter=sep))

def pdf(a, b):
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        for path, prefix in [(a, 'new'), (b, 'ref')]:
            subprocess.run(['pdftoppm', '-r', '70', '-png', str(path), str(temp / prefix)],
                           capture_output=True, check=True, timeout=120)
        pages = [sorted(temp.glob(f'{prefix}-*.png')) for prefix in ('new', 'ref')]
        if len(pages[0]) != len(pages[1]) or not pages[0]:
            return {'verdict': 'PDF page count differs', 'pages': list(map(len, pages))}
        compared = [pixels(x.read_bytes(), y.read_bytes()) for x, y in zip(*pages, strict=True)]
        exact = all(x['verdict'] == 'identical pixels' for x in compared)
        return {'verdict': 'identical rendered PDF' if exact else 'PDF render differs', 'pages': compared}

def workbook(a, b):
    from openpyxl import load_workbook
    wa, wb = [load_workbook(p, read_only=True, data_only=True) for p in (a,b)]
    try:
        if wa.sheetnames != wb.sheetnames:
            return {'verdict': 'workbook sheets differ', 'sheets': [wa.sheetnames, wb.sheetnames]}
        sheets = {name: values(*[list(w[name].values) for w in [wa, wb]]) for name in wa.sheetnames}
        same = all(s['verdict'] == 'table values match' for s in sheets.values())
        return {'verdict': 'workbook values match' if same else 'workbook values differ', 'sheets': sheets}
    finally:
        wa.close()
        wb.close()

def reference_for(backup, rel):
    exact = backup / rel
    if exact.is_file():
        return exact
    if rel.parts[0] not in ('results', 'notebooks') or len(rel.parts) < 3:
        return None
    # The same figure can be flattened into the historical results directory.
    candidates = [backup / root / rel.parts[1] / name
                  for root in ('results', 'notebooks')
                  for name in (rel.name, f'named-figure/{rel.name}')]
    found = {p for p in candidates if p.is_file()}
    return next(iter(found)) if len(found) == 1 else None

def compare(new, ref):
    suffix = new.suffix.lower()
    if suffix in ('.png', '.jpeg', '.jpg', '.tiff'):
        result = pixels(new.read_bytes(), ref.read_bytes())
    elif suffix == '.pdf':
        result = pdf(new, ref)
    elif suffix == '.xlsx':
        result = workbook(new, ref)
    elif suffix in ('.csv', '.tsv', '.tab'):
        result = values(table(new), table(ref))
    else:
        result = {'verdict': 'binary or text differs'}
    return result

def records(run, backup, generated):
    for rel, new in generated:
        if new.name.startswith('.') or new.suffix in ('.pyc', '.ipynb'):
            continue
        ref = reference_for(backup, rel)
        row = {'artifact': str(rel), 'file': str(new), 'sha256': sha(new),
               'reference': str(ref) if ref else ''}
        if ref:
            row['reference_sha256'] = sha(ref)
            try:
                if row['sha256'] == row['reference_sha256']:
                    if new.suffix.lower() in ('.png', '.jpeg', '.jpg', '.tiff'):
                        with Image.open(new) as im:
                            im.load()
                    if new.suffix.lower() == '.pdf':
                        subprocess.run(['pdfinfo', str(new)], capture_output=True, check=True, timeout=20)
                    row['verdict'] = 'identical bytes'
                else:
                    row.update(compare(new, ref))
            except Exception as error:
                row.update(verdict='comparison error', detail=f'{type(error).__name__}: {error}')
        else:
            row['verdict'] = 'no backup counterpart'
        yield row


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.row = []
        if tag in ('th','td') and self.row is not None:
            self.cell = [tag, dict(attrs).get('rowspan','1'), dict(attrs).get('colspan','1'), '']

    def handle_data(self, data):
        if self.cell is not None:
            self.cell[-1] += data

    def handle_endtag(self, tag):
        if tag in ('th','td') and self.cell is not None:
            self.cell[-1] = ' '.join(self.cell[-1].split())
            self.row.extend(self.cell)
            self.cell = None
        if tag == 'tr' and self.row is not None:
            self.rows.append(self.row)
            self.row = None

def html_table(a, b):
    tables = []
    for text in (a, b):
        parser = TableParser()
        parser.feed(text)
        tables.append(parser.rows)
    return values(*tables)


def inline(new, reference):
    def outputs(cell):
        for out in cell.get('outputs', []):
            data = out.get('data', {})
            for mime in ('image/png', 'image/svg+xml', 'text/html', 'text/plain'):
                value = data.get(mime, '')
                text = ''.join(value) if isinstance(value, list) else value
                if not text:
                    continue
                if mime == 'text/html' and '<table' not in text:
                    continue
                if mime == 'text/plain' and (re.search(r'<[^>]+ (?:at 0x[\da-f]+|object)>', text)
                                             or re.search(r'0x[\da-f]{6,}', text)):
                    continue
                yield mime, text
                break
    for i, (fresh, old) in enumerate(zip(new['cells'], reference['cells'], strict=True), 1):
        fresh_outputs, old_outputs = list(outputs(fresh)), list(outputs(old))
        if not fresh_outputs and not old_outputs:
            continue
        for j in range(max(len(fresh_outputs), len(old_outputs))):
            a = fresh_outputs[j] if j < len(fresh_outputs) else (None, None)
            b = old_outputs[j] if j < len(old_outputs) else (None, None)
            row = {'artifact': f'inline cell {i} output {j+1}', 'mime': a[0], 'reference_mime': b[0]}
            if not a[0] or not b[0]:
                row['verdict'] = 'no counterpart' if not b[0] else 'reference output absent from rerun'
            elif a[0] != b[0]:
                row['verdict'] = 'display format differs'
            elif a[0] == 'image/png':
                row.update(pixels(base64.b64decode(a[1]), base64.b64decode(b[1])))
            elif a[0] == 'text/html':
                row.update(html_table(a[1], b[1]))
            else:
                ax = re.sub(r'id="T_[\da-f]{5}"|#T_[\da-f]{5}', '', a[1])
                bx = re.sub(r'id="T_[\da-f]{5}"|#T_[\da-f]{5}', '', b[1])
                row['verdict'] = 'identical display' if ax == bx else 'display differs'
                if ax != bx and a[0] == 'text/plain':
                    row.update(value=ax[:240], backup_value=bx[:240])
            yield row
