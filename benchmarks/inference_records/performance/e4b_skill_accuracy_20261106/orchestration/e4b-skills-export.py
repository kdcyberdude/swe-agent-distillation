from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys

ROOT=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
STATE=Path('/alex/gemma_swe_artifacts/e4b_skill_accuracy_20261106')
DEST=ROOT/'benchmarks/inference_records/performance/e4b_skill_accuracy_20261106'
paths=[DEST]
def copy(source, target):
    expected=hashlib.sha256(source.read_bytes()).digest()
    shutil.copy2(source,target)
    assert hashlib.sha256(target.read_bytes()).digest()==expected

for name in sys.argv[1:]:
    assert json.loads((STATE/name/'completion.json').read_text())['complete']
    subprocess.run([sys.executable,'/tmp/e4b-skills-retain-closed.py',name],check=True)
    for suffix in ['.metrics.json','.retention.json']:
        copy(STATE/(name+suffix),DEST/(name+suffix))
    paths.append(ROOT/'benchmarks/inference_records'/name)
    paths.extend(Path(x['retained_directory']) for x in json.loads((STATE/(name+'.retention.json')).read_text()))
for name in ['spec.yaml','experiment-log.yaml','strategy-digest.md','source-digest.md']:
    copy(STATE/name,DEST/name)
for path in (STATE/'analysis').glob('*.json'):
    if path.name.endswith('.payload.json'):continue
    copy(path,DEST/path.name)
for source in [STATE/'logs/file-tools-probe.json',STATE/'logs/sampling-wire-probe-2.json']:
    copy(source,DEST/source.name)
subprocess.run(['git','add','--',*map(str,paths)],cwd=ROOT,check=True)
print(json.dumps(dict(closed_runs=sys.argv[1:],staged_paths=len(paths))))
