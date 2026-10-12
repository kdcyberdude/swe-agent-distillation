"""Actual unchanged collector/learner public-interface CPU proof for TRAIN47."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'baseline32k-small-grpo-task46-binding-review-v1.py'
SOURCE_SHA='b21aafd337e372e437db57f7a51d2076ed4769acff899e96f9e54a8d61de20f5'

def source():
    raw=SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError('Earned original public-interface review source changed')
    original=code=raw.decode()
    pairs=[('task46','task47'),('TASK46','TASK47'),('TRAIN46','TRAIN47'),('rich_3675','requests_7309'),
        ("len(prior['consumed_groups']) == 3","len(prior['consumed_groups']) == 4"),
        ('consumed31+40+43','consumed31+40+43+46'),
        ('exact_consumed_task_numbers=[31,40,43]','exact_consumed_task_numbers=[31,40,43,46]'),
        ('task_number=46','task_number=47'),
        ("    packet['source_sha256'].update(sources)\n",
         "    controls_proof = json.loads(ref(binder.CONTROL_PROOF) and binder.CONTROL_PROOF.read_text())\n"
         "    for path in (binder.CONTROL_PROOF, *(Path(controls_proof[name]['path']) for name in ('immutable_original_source', 'new_source'))):\n"
         "        sources[str(path)] = ref(path)['sha256']\n"
         "    packet['source_sha256'].update(sources)\n")]
    counts=[]
    for before,after in pairs:
        count=code.count(before)
        if not count or after in code:raise ValueError('Review exact source seam changed: '+before)
        counts.append(count);code=code.replace(before,after)
    inverse=code
    for (before,after),count in reversed(list(zip(pairs,counts))):
        if inverse.count(after)!=count:raise ValueError('Review inverse count changed')
        inverse=inverse.replace(after,before)
    if inverse!=original:raise ValueError('Whole original review inverse failed')
    ast.parse(code);return code

if __name__=='__main__':
    if sys.argv[1:]!=['--review']:print('{"default_off":true,"GPU_Docker_framework_calls":0}')
    else:
        module=ModuleType('_task47_actual_interface_review');module.__file__=str(Path(__file__).resolve())
        exec(compile(source(),str(SOURCE)+':task47', 'exec'),vars(module))
        value=module.review()
        value['review_source_inverse_verified']=True
        value['reviewed_source_sha256'][str(SOURCE)]=SOURCE_SHA
        value['reviewed_source_sha256'][str(Path(__file__).resolve())]=module.ref(__file__)['sha256']
        module.OUTPUT.open('x').write(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(passed=True,seconds=value['seconds'],output=str(module.OUTPUT),sha256=module.ref(module.OUTPUT)['sha256'])))
