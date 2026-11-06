import hashlib
import json
from pathlib import Path
import shutil
import sys

root=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
sys.path.insert(0,str(root/'benchmarks'))
from retain_inference import retain_episode
state=Path('/alex/gemma_swe_artifacts/e4b_skill_accuracy_20261106')
for name in sys.argv[1:]:
    run=state/name
    assert json.loads((run/'completion.json').read_text())['complete']
    cohort=json.loads((run/'cohort.json').read_text())
    model=run/'gemma-4-e4b-it-qat-w4a16-ct'
    receipts=[]
    for task in cohort:
        source=model/'episodes'/task['instance_id']
        retained=retain_episode(source)
        assert retained is not None
        extras={}
        for filename in ('actor_isolation.json','actor_stderr.log','actor_finished.json'):
            path=source/filename
            if path.is_file():
                target=retained/filename
                shutil.copyfile(path,target)
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
                extras[filename]=digest
        receipts.append(dict(task_number=task['number'],instance_id=task['instance_id'],
            retained_directory=str(retained),extra_sha256=extras))
    output=state/(name+'.retention.json')
    output.write_text(json.dumps(receipts,indent=2)+'\n')
    assert json.loads(output.read_text())==receipts
    print(json.dumps(dict(run=name,verified_episodes=len(receipts))))
