"""Audit all exact-word cases and require a prospective5% gain against current v3."""
import argparse
import inspect
import json
import math
from pathlib import Path

try:
    from . import large_sft_fresh_weight_readout as parent
except ImportError:
    import large_sft_fresh_weight_readout as parent

base=parent.base
SEAMS=[("native=t['original_raw_decode'];candidate=t['existing_Marlin_decode']",
    "native=t['current_v3_decode'];candidate=t['candidate_v4_decode']"),
    ("plan['maximum_decode_to_raw_cost_ratio']","plan['maximum_decode_to_current_cost_ratio']")]


def source():
    original=inspect.getsource(parent.records);changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


namespace=dict(vars(parent));exec(compile(source(),__file__+':same_semantics_current_cost_gate','exec'),namespace)
records=namespace['records']


def closed(directory):
    directory=Path(directory);job=base.read(directory/'job.json');launch=base.read(directory/'launch.json');receipt=base.read(directory/'receipt.json')
    assert base.sha(directory/'job.json')==launch['job_sha256'] and job['source_sha256']==launch['source_sha256']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    assert receipt['reason']=='completed' and receipt['exit_code']==0 and not receipt['timed_out']
    for name,digest in job['source_sha256'].items():assert base.sha(directory/'sources'/digest)==digest,name
    path=job['command'][job['command'].index('--plan')+1];plan=base.read(directory/'sources'/job['source_sha256'][path])
    assert plan['maximum_decode_to_current_cost_ratio']==.95 and plan['Marlin_64x128_decoder_v4']
    for key in ('tested_decoder_source','current_decoder_source'):
        ref=plan[key];assert job['source_sha256'][ref['path']]==ref['sha256']
    result=base.read(directory/'worker/result.json');costs=records(result,plan)
    timed=[row for row in result['records'] if row['decode_seconds'] is not None]
    for cost,row in zip(costs,timed,strict=True):
        t=row['decode_seconds'];assert set(t)=={'original_raw_decode','current_v3_decode','candidate_v4_decode'}
        assert all(math.isfinite(v) and v>0 for v in t.values())
        cost.update(current_seconds=t['current_v3_decode'],candidate_seconds=t['candidate_v4_decode'],
            raw_seconds=t['original_raw_decode'],candidate_to_raw_diagnostic=t['candidate_v4_decode']/t['original_raw_decode'])
    return dict(schema='large_sft_marlin_weight_decode_v4_readout_v1',complete=True,passed=all(c['passed'] for c in costs),
        native_CUDA_repack_and_BF16_word_semantics_passed=True,all_decode_cost_gates_passed=all(c['passed'] for c in costs),
        tested_decoder_source=plan['tested_decoder_source'],current_decoder_source=plan['current_decoder_source'],
        costs=costs,maximum_decode_to_current_cost_ratio=.95,
        job=dict(path=str(directory/'job.json'),sha256=base.sha(directory/'job.json')),
        result=dict(path=str(directory/'worker/result.json'),sha256=base.sha(directory/'worker/result.json')),
        arithmetic_changed=False,model_memory_admitted=False,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
