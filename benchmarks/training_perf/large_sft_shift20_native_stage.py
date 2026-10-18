"""Native controls for moving local layer20 from GPU3 to GPU0.

Use the unchanged stage bootstrap, native codec,27 cache sites, full six
proxy documents, two passes and original GPU/host caps. Only the admitted
owned ranges change; these controls do not qualify a training topology.
"""
from types import FunctionType

try:
    from . import large_sft_cached_stage_memory_probe as parent
except ImportError:
    import large_sft_cached_stage_memory_probe as parent

stage=parent.parent
base=parent.base
STAGES={0:(9,21),3:(21,29)}
native_validate=FunctionType(stage.validate_plan.__code__,{**stage.validate_plan.__globals__,'STAGES':STAGES},'native_validate')


def validate_plan(plan):
    assert plan['shift_local20_to_GPU0_native_control'] is True
    assert plan['worker_seconds']==600 and plan['host_bound_GiB']==64
    assert plan['GPU_cap_bytes']==(28 if plan['physical_gpu']==0 else 22)*2**30
    native_validate({**plan,'worker_seconds':360})
    return plan


def run(plan,output):
    import torch
    with parent.cache.binding() as setup,stage.memory.Meter(torch).binding() as meter:
        stage._run(validate_plan(plan),output,'stage')
    result=base.read(output/'result.json')
    result.update(encoded_allocator_memory=meter.report(),immutable_setup_cache=setup,
        shifted_local_layer20_native_control=True,full_model_topology_admitted=False,scope=__doc__)
    base.write(output/'result.json',result)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
