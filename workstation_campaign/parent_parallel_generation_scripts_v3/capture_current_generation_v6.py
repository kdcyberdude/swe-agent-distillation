from pathlib import Path
import subprocess
source=Path('/tmp/capture_six_gpu_generation_v3.py').read_text()
source=source.replace('slot_001/original_owned.json','slot_003/original_owned.json').replace('AGENTICFP8REPEAT32K5090V1F01A01','AGENTICFP8REPEAT32K5090V1F01A03')
source=source.replace('SECONDARYCOHORTQUEUEV2_CPU1/task_07/original_owned.json','SECONDARYCOHORTQUEUEV3_CPU1/task_08/original_owned.json').replace('AGENTICFP8COMP32KV107','AGENTICFP8COMP32KV108')
source=source.replace('current_actual_six_gpu_generation_v3.json','current_actual_six_gpu_generation_v6.json')
target=Path('/tmp/capture_six_gpu_generation_v6.py')
with target.open('x') as file:
    file.write(source)
raise SystemExit(subprocess.call(['/usr/bin/python3',str(target)]))
