from pathlib import Path
import csv,json

ROOT=Path(__file__).resolve().parents[1]
def index():
    paths={}
    for folder in ('prl_v33','inputs','random','nonlinear','analysis'):
        for path in sorted((ROOT/'data'/folder).rglob('*')):
            if path.is_file():paths[path.name]=path
    return paths

def read(name):
    path=index()[name]
    if path.suffix=='.csv':
        with path.open(encoding='utf8',newline='') as stream:return list(csv.DictReader(stream))
    return json.loads(path.read_text(encoding='utf8'))

def number(value):
    if value in ('',None,'None'):return None
    return float(value)

def valid(value):return value is True or value=='True'
