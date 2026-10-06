import json
from pathlib import Path
import subprocess
R=Path('/home/kd/Desktop/proj/gemma_swe')
state=json.loads((R/'grpo_workstation_lab/orchestration/state.json').read_text())
first=[row for row in state['active_lab_jobs'] if row['id'].startswith('AGENTICFP8REPEAT32K5090V1F')]
second=[row for row in state['active_lab_jobs'] if row['id'].startswith('AGENTICFP8COMP32KV1')]
assert len(first)==len(second)==1
rows=json.loads((R/'openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/prospective_queue_v1.json').read_text())['remaining_tasks']
selected=next(row for row in rows if row['run_id']==first[0]['id'])
first_owner=f"openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/slot_{selected['slot']:03d}/original_owned.json"
number=int(second[0]['id'][-2:])
progress='SECONDARYCOHORTQUEUEV3_CPU1' if number==8 else 'SECONDARYCOHORTQUEUEV5_CPU1'
second_owner=f"openscience_workstation_lab/experiments/{progress}/task_{number:02d}/original_owned.json"
source=Path('/tmp/capture_six_gpu_generation_v3.py').read_text()
source=source.replace('openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/slot_001/original_owned.json',first_owner).replace('AGENTICFP8REPEAT32K5090V1F01A01',first[0]['id'])
source=source.replace('openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV2_CPU1/task_07/original_owned.json',second_owner).replace('AGENTICFP8COMP32KV107',second[0]['id'])
source=source.replace('current_actual_six_gpu_generation_v3.json','current_actual_six_gpu_generation_v8.json')
target=Path('/tmp/capture_six_gpu_generation_v8.py')
with target.open('x') as file:
    file.write(source)
raise SystemExit(subprocess.call(['/usr/bin/python3',str(target)]))
