import hashlib,json
from pathlib import Path
paths=json.loads(Path('/paths.json').read_text());result={}
for phase,location in paths.items():
 rows=[];run=Path(location)
 for region in ('cache','tmp'):
  for p in sorted((run/region).rglob('*.best_config')):
   assert p.stat().st_size<1024**2
   data=p.read_bytes();value=json.loads(data)
   rows.append(dict(relative=str(p.relative_to(run)),sha256=hashlib.sha256(data).hexdigest(),value=value))
 result[phase]=rows
print(json.dumps(result))
