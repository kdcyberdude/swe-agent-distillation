from pathlib import Path
import json,subprocess
R=Path('/home/kd/Desktop/proj/gemma_swe')
state=json.loads((R/'grpo_workstation_lab/orchestration/state.json').read_text())
first=[x for x in state['active_lab_jobs'] if x['id'].startswith('AGENTICFP8REPEAT32K5090V1F')]
second=[x for x in state['active_lab_jobs'] if x['id'].startswith('AGENTICFP8COMP32KV1')]
assert len(first)==len(second)==1
rows=json.loads((R/'openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/prospective_queue_v1.json').read_text())['remaining_tasks']
selected=next(x for x in rows if x['run_id']==first[0]['id'])
first_owner=f"openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/slot_{selected['slot']:03d}/original_owned.json"
number=int(second[0]['id'][-2:]);queue='SECONDARYCOHORTQUEUERECOVERY1_CPU1' if number==9 else 'SECONDARYCOHORTQUEUEV7_CPU1'
second_owner=f'openscience_workstation_lab/experiments/{queue}/task_{number:02d}/original_owned.json'
source=(R/'workstation_campaign/parent_parallel_generation_scripts_v3/capture_six_gpu_generation_v8.py').read_text()
source=source.replace('openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/slot_004/original_owned.json',first_owner).replace('AGENTICFP8REPEAT32K5090V1F01A04',first[0]['id'])
source=source.replace('openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV3_CPU1/task_08/original_owned.json',second_owner).replace('AGENTICFP8COMP32KV108',second[0]['id'])
source=source.replace('current_actual_six_gpu_generation_v8.json','current_actual_six_gpu_generation_v10.json')
target=Path('/tmp/root_capture_six_gpu_generation_v10.py')
with target.open('x') as file:file.write(source)
raise SystemExit(subprocess.call(['/usr/bin/python3',str(target)]))
