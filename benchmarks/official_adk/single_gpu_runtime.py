import json
import os
from pathlib import Path
import subprocess
import runtime

os.umask(0o022)
os.chmod('/private-input', 0o700)
work=Path('/kaggle/working')
os.chmod(work, 0o711)
(work/'tmp').mkdir(exist_ok=True);os.chmod(work/'tmp',0o711)
(work/'episodes').mkdir(exist_ok=True)
os.chown(work/'episodes',0,work.stat().st_gid);os.chmod(work/'episodes',0o770)
for name in ['swegemma','adk_eval_core','adk_submission']:
    os.chmod(Path('/opt/adk/lib/python3.12/site-packages')/name,0o700)
subprocess.run(['git','config','--system','--add','safe.directory','*'],check=True)
config=json.loads((work/'config.json').read_text())
if config.get('cloak_task_libraries'):
    from actor_isolation import cloak_libraries
    cloak_libraries(config['cloak_task_libraries'])
runtime.setup_environment()
runtime.serve(config)
