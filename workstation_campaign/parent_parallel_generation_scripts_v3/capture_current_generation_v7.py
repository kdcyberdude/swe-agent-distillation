import json
from pathlib import Path
import subprocess
R=Path('/home/kd/Desktop/proj/gemma_swe')
state=json.loads((R/'grpo_workstation_lab/orchestration/state.json').read_text())
live=[row for row in state['active_lab_jobs'] if row['id'].startswith('AGENTICFP8REPEAT32K5090V1F')]
assert len(live)==1
rows=json.loads((R/'openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/prospective_queue_v1.json').read_text())['remaining_tasks']
selected=next(row for row in rows if row['run_id']==live[0]['id'])
owner_path=f"openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/slot_{selected['slot']:03d}/original_owned.json"
source=Path('/tmp/capture_six_gpu_generation_v3.py').read_text()
source=source.replace('openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/slot_001/original_owned.json',owner_path)
source=source.replace('AGENTICFP8REPEAT32K5090V1F01A01',live[0]['id'])
source=source.replace('SECONDARYCOHORTQUEUEV2_CPU1/task_07/original_owned.json','SECONDARYCOHORTQUEUEV3_CPU1/task_08/original_owned.json').replace('AGENTICFP8COMP32KV107','AGENTICFP8COMP32KV108')
source=source.replace('current_actual_six_gpu_generation_v3.json','current_actual_six_gpu_generation_v7.json')
target=Path('/tmp/capture_six_gpu_generation_v7.py')
with target.open('x') as file:
    file.write(source)
raise SystemExit(subprocess.call(['/usr/bin/python3',str(target)]))
