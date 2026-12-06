import csv
import json
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from compare import sha

base = Path(__file__).resolve().parents[1]
report = base / 'artifact-comparisons.csv'
rows = list(csv.DictReader(report.open()))
seen = {r['path']: r['sha256'] for r in rows if r['sha256']}

def verify(item):
    path, digest = item
    p = Path(path)
    try:
        if sha(p) != digest:
            return {'file': path, 'status': 'checksum mismatch'}
        suffix = p.suffix.lower()
        if suffix in ('.png','.jpg','.jpeg','.tif','.tiff'):
            with Image.open(p) as im:
                im.load()
                checked = f'opened {im.size[0]}×{im.size[1]}'
        elif suffix == '.svg':
            ET.parse(p)
            checked = 'opened SVG'
        elif suffix == '.pdf':
            subprocess.run(['pdfinfo', path], capture_output=True, check=True, timeout=20)
            checked = 'opened PDF'
        elif suffix == '.xlsx':
            from openpyxl import load_workbook
            book = load_workbook(p, read_only=True)
            checked = f'opened workbook with {len(book.sheetnames)} sheets'
            book.close()
        elif suffix in ('.csv','.tsv','.txt'):
            with p.open('rb') as stream:
                stream.read(4096)
            checked = 'readable'
        else:
            checked = 'checksum verified'
        return {'file': path, 'status': 'verified', 'check': checked, 'sha256': digest}
    except Exception as error:
        return {'file': path, 'status': f'{type(error).__name__}: {error}'}

with ThreadPoolExecutor(6) as pool:
    checked = list(pool.map(verify, seen.items()))
failures = [r for r in checked if r['status'] != 'verified']
data = {'total': len(checked), 'verified': len(checked) - len(failures),
        'figures_opened': sum('opened' in r.get('check','') and 'workbook' not in r.get('check','') for r in checked),
        'failures': failures, 'files': checked}
(base/'artifact-verification.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps({k:v for k,v in data.items() if k != 'files'},indent=2))
