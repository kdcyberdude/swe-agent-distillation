"""Unchanged remaining-index strict reader for exact fresh template job routes."""
import ast
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_next_readout_v5_resume_20261008 as prior

SOURCE=Path(prior.__file__).resolve()
SOURCE_SHA='69c31b6b9cd3d3cb4ba397c529fd63b7b42698535e8006958f351da2543c2e7f'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SOURCE_SHA:raise ValueError('Frozen exact manifest-flags reader changed')


def prepared(index):
    if type(index) is not int or index not in (3,4,5):raise ValueError('Exactly original remaining indices3..5 required')
    namespace=prior.prepared(index);prefix='grpo31-base-epoch-group-seed'+str(index)+'-resume-20261008'
    namespace.update(__file__=str(Path(__file__).resolve()),
        JOB=namespace['ROOT']/('benchmarks/results/training_perf/gpu_queue/jobs/grpo31_BASE_epoch_seed'+str(index)+'_resume_20261008_v5'),
        GPU_PLAN=namespace['HERE']/(prefix+'-admitted-plan-v5.json'),GPU_PREP=namespace['HERE']/(prefix+'-preparation-v4.json'),
        MANIFEST_PREP=namespace['HERE']/(prefix+'-manifest-preparation-v4.json'),CPU_PREP=namespace['HERE']/(prefix+'-readout-preparation-v6.json'),
        ADMITTED=namespace['HERE']/(prefix+'-readout-admitted-plan-v7.json'))
    tree,_=prior.archive_tree(index);seams=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and node.value=='grpo31_base_epoch_next_supervisor_v3_resume_20261008.py':
            node.value='grpo31_base_epoch_next_supervisor_v4_resume_20261008.py';seams+=1
    if seams!=1:raise ValueError('Exact new template supervisor filename required')
    exec(compile(tree,__file__+':exact-template archive route','exec'),namespace)
    return namespace


def main():
    namespace={**prior.main.__globals__,'prepared':prepared,'__file__':__file__}
    function=FunctionType(prior.main.__code__,namespace,prior.main.__name__,prior.main.__defaults__,prior.main.__closure__)
    function.__kwdefaults__=prior.main.__kwdefaults__
    return function()


if __name__=='__main__':main()
