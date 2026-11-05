from pathlib import Path
import json
import sys
sys.path.insert(0,'/reproduction')
bootstrap=Path('/reproduction/bootstrap.py').read_text().split('config=json.loads')[0]
exec(compile(bootstrap,'bootstrap-permissions','exec'))
from actor_isolation import install
from swegemma.context import SwegemmaContext
from swegemma.sandbox.subprocess import SubprocessManager
manager=SubprocessManager(base_dir=Path('/kaggle/working/tmp'))
sid=manager.start()
episode=Path('/kaggle/working/episodes/smoke2');episode.mkdir()
install(episode)
context=SwegemmaContext(docker_manager=manager,container_id=sid,problem_statement='isolation fixture')
try:
 context.start_agent_session()
 result=manager.exec(sid,'id -u; echo verified > /workspace/probe; cat /workspace/probe; test ! -r /private-input/data/tasks.jsonl')
 assert result.exit_code==0,(result.stdout,result.stderr)
 assert 'verified' in result.stdout
 print(json.dumps({'pass':True,'shell_output':result.stdout,'checks':json.loads((episode/'actor_isolation.json').read_text())}))
 context.stop_agent_session()
finally:
 manager.stop(sid)
