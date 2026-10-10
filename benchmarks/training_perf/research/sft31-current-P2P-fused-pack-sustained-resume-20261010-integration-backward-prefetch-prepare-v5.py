"""Held V5 reverse-prefetch packet; explicit original Ready V4 transition."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
OLD='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


worker=load(HERE/(PREFIX+'worker-v5.py'),'held_backward_V5_worker')


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def build(mode,proof=None):
    path=HERE/(OLD+f'prepare-{mode}-v4.json')
    expected={'integration':'45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320',
              'sustained':'5fe03b0d6de2818f9ac53913fe5866a09dbd7a3b496b0f5b2643eff810934bc4'}
    worker.require(ref(path)['sha256']==expected[mode],'Frozen complete Ready V4 workload packet')
    plan=deepcopy(worker.read(path))
    label='sft31_current_P2P_fused_pack_'+mode+'_backward_prefetch_resume_20261010_v5'
    plan.update(schema='default_off_continuous_combined_backward_prefetch_successor_v5',
        prepared_utc=datetime.now(timezone.utc).isoformat(),job_label=label,
        backward_prefetch_prerequisites=deepcopy(worker._backward_refs),
        declared_earned_field_changes=sorted(worker.EARNED_FIELD_CHANGES),
        expected_dynamic_counts=worker.counts(6) if mode=='integration' else
            {**plan['expected_dynamic_counts'],'async_gathers':'118*(N+1)','synchronous_gathers':1})
    plan['two_buffer_prefetch'].update(phase='forward_and_backward',phases=['forward','backward'],backward_prefetch=True)
    plan['layer_sharded_binding']['backward_prefetch']=True
    plan['source_check'].update(passed=proof is not None,proof=proof)
    plan['source_preparation_verification']['proof']=proof
    command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v5.py')),
        '--run','--plan',str(worker.APS[mode]),'--output','{output}']
    plan['future_queue_schema'].update(label=label,command=command)
    plan['held_commands']['controller']=command
    plan['held_commands']['child'][4]=str(worker.ENTRY);plan['held_commands']['child'][7]=str(worker.APS[mode])
    plan['root_binding'].update(AP_path=str(worker.APS[mode]),
        MF_path=str(HERE/(PREFIX+f'queue-manifest-{mode}-v5.json')),
        concrete_output=str(worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker'))
    registry=dict(plan['source_sha256']);registry[str(path)]=expected[mode]
    for value in worker._backward_refs.values():registry[value['path']]=value['sha256']
    component=worker.read(worker._backward_refs['component_source_proof']['path'])
    registry.update({name:value['sha256'] for name,value in component['source_pins'].items()})
    for suffix in ('worker-v5.py','controller-v5.py','prepare-v5.py','proof-v5.py','guide-v5.md'):
        value=ref(HERE/(PREFIX+suffix));registry[value['path']]=value['sha256']
    if proof is not None:registry[proof['path']]=proof['sha256']
    plan['source_sha256']=registry
    worker.validate_mount_transition(plan)
    worker.validate_backward_transition(plan)
    return plan


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if not args.prepare:print('{"default_off":true,"GPU_calls":0}');return
    path=HERE/(PREFIX+'proof-v5.json');proof=worker.read(path)
    worker.require(proof['passed'] and all(proof['gates'].values()) and proof['framework_imports']==proof['GPU_calls']==0,
                   'Actual ready/reverse lifetime and source-only count transition proof')
    for mode,target in worker.PREPS.items():
        worker.require(not target.exists(),'Immutable held reverse-prefetch packet')
        worker.write(target,build(mode,ref(path)))
    print(json.dumps(dict(default_off=True,dispatch_allowed=False,packets=[str(path) for path in worker.PREPS.values()])))


if __name__=='__main__':main()
