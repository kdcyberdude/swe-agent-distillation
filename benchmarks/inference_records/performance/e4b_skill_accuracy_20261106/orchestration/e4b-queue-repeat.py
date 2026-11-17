from pathlib import Path
import json
import subprocess
import sys
import time

state=Path('/alex/gemma_swe_artifacts/e4b_skill_accuracy_20261106')
identifier,prefix,submission=sys.argv[1:]
deadline=time.monotonic()+2500
while True:
    try:
        log=json.loads((state/'experiment-log.yaml').read_text())
        entry=next((x for x in log['experiments'] if x['id']==identifier),{})
    except json.JSONDecodeError:
        entry={}
    if entry.get('decision') and any(x['run']==prefix+'-a' for x in entry.get('samples',[])):
        break
    if time.monotonic()>deadline:
        raise TimeoutError('Exploratory run did not close; no successor admitted')
    time.sleep(2)
next_measurement=entry['decision']['next_measurement']
print(json.dumps(dict(id=identifier,decision=entry['decision']['decision'],next_measurement=next_measurement)),flush=True)
if next_measurement in ['confirm','add_sample']:
    subprocess.run([sys.executable,'/tmp/e4b-skills-run.py','run',identifier,prefix+'-b',submission],check=True)
