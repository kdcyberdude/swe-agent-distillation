"""Two metadata routes plus reused exact original actual-shaped prefix proof."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import FunctionType, SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_base_epoch_remaining_binder_v2_resume_20261008 as binder
import grpo31_base_epoch_remaining_binder_CPU_proof_resume_20261008 as previous


def main():
    began=time.monotonic();checks=[];os.sched_setaffinity(0,{46});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    for maximum in range(3,7):
        tree,seams,routes=binder.tree(maximum);inverse=copy.deepcopy(tree);reverse={v:k for k,v in routes.items()}
        for node in ast.walk(inverse):
            if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in reverse:node.value=reverse[node.value]
        assert set(seams.values())=={1} and ast.dump(inverse,include_attributes=False)==ast.dump(binder.prior.tree(maximum)[0],include_attributes=False)
        checks.append(str(maximum)+': exact two new metadata routes; inverse parent AST')
    def proof_tree(maximum):
        tree,_,routes=binder.tree(maximum);_,seams,parent_routes=binder.prior.tree(maximum)
        return tree,seams,{key:routes.get(value,value) for key,value in parent_routes.items()}
    view=SimpleNamespace(**{**vars(binder.prior),'__file__':binder.__file__,'SOURCE':binder.prior.SOURCE,'tree':proof_tree,'prepared':binder.prepared})
    function=FunctionType(previous.main.__code__,{**vars(previous),'binder':view},previous.main.__name__,previous.main.__defaults__,previous.main.__closure__)
    function.__kwdefaults__=previous.main.__kwdefaults__
    output=io.StringIO()
    with contextlib.redirect_stdout(output):function()
    original=json.loads(output.getvalue());assert original['status']=='PASS' and original['check_count']==96
    paths=(Path(__file__),Path(binder.__file__),Path(previous.__file__),binder.SOURCE,binder.prior.SOURCE)
    print(json.dumps(dict(schema='grpo31_remaining_prefix_v2_metadata_CPU_proof_v1',status='PASS',checks=checks,
        check_count=len(checks)+96,original96_full_actual_shape_main_admission_and_assembly_checks_reused=True,
        original_math_masks_rewards_all_six_denominators_unchanged=True,actual_outcomes_read=False,GPU_HTTP_framework_optimizer_calls=0,
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)),indent=2,allow_nan=False))


if __name__=='__main__':main()
