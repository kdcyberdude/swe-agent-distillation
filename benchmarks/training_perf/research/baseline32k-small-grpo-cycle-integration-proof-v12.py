"""Actual fresh TRAIN47 entry12 routes; unadmitted original packet only in RAM."""
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'baseline32k-small-grpo-cycle-integration-proof-v9.py'
SOURCE_SHA='36d68114668542c92969a8fb88972a5b4c8551b092c123bca6ef61994f7caae3'

def source():
    raw=SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError('Original controller source proof changed')
    original=code=raw.decode()
    pairs=[('task46','task47'),('TASK46','TASK47'),('TRAIN46','TRAIN47'),('requests_7309','requests_7328'),('rich_3675','requests_7309'),
        ("len(prior['consumed_groups']) == 3","len(prior['consumed_groups']) == 4"),
        ('consumed31+40+43','consumed31+40+43+46'),
        ('exact_consumed_task_numbers=[31,40,43]','exact_consumed_task_numbers=[31,40,43,46]'),
        ('task_number=46','task_number=47'),
        ('cycle-entry-v9.py','cycle-entry-v12.py'),('cycle-learner-v9.py','cycle-learner-v12.py'),('cycle-launch-v9.py','cycle-launch-v12.py'),
        ('cycle-integration-proof-v9.json','cycle-integration-proof-v12.json'),
        ('entry9','entry12'),('learner9','learner12'),('launch9','launch12'),
        ("    packet['source_sha256'].update(sources)\n",
         "    extra = json.loads((HERE/'baseline32k-small-grpo-task47-binding-PREP-v1.json').read_text())['source_sha256']\n"
         "    packet['source_sha256'].update(extra)\n    packet['source_sha256'].update(sources)\n")]
    counts=[]
    for before,after in pairs:
        count=code.count(before)
        if not count or after in code:raise ValueError('Controller proof exact seam changed: '+before)
        counts.append(count);code=code.replace(before,after)
    inverse=code
    for (before,after),count in reversed(list(zip(pairs,counts))):
        if inverse.count(after)!=count:raise ValueError('Controller proof inverse count changed')
        inverse=inverse.replace(after,before)
    if inverse!=original:raise ValueError('Whole original controller proof inverse failed')
    return code

if __name__=='__main__':
    if sys.argv[1:]!=['--review']:print('{"default_off":true,"GPU_Docker_framework_calls":0}')
    else:
        module=ModuleType('_task47_root12_actual_review');module.__file__=str(Path(__file__).resolve())
        exec(compile(source(),str(SOURCE)+':task47-root12', 'exec'),vars(module))
        value=module.review();value['proof_source_inverse_verified']=True
        value['freshly_checked_compact_source_sha256'][str(SOURCE)]=SOURCE_SHA
        value['freshly_checked_compact_source_sha256'][str(Path(__file__).resolve())]=module.ref(__file__)['sha256']
        value['RAM_packet_scope']='Original held/unadmitted9 packet copied in RAM with new47 task/snapshot/exactprior carry/closure; no authority/admission created.'
        module.OUTPUT.open('x').write(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(passed=True,seconds=value['seconds'],output=str(module.OUTPUT),sha256=module.ref(module.OUTPUT)['sha256'])))
