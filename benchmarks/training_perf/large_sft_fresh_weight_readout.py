"""Check fresh v3 decoded words and prospective cost gates on both GPU types."""
import argparse
import json
import math
from pathlib import Path

try:
    from . import large_sft_run as base
except ImportError:
    import large_sft_run as base


LABELS=['all_65536_scale_words_all16_nibbles','grouped_QKV_repeated_KV',
    'checkpoint.model.language_model.layers.20.mlp.gate_proj',
    'checkpoint.model.language_model.layers.17.self_attn.q_proj']


def records(report,plan):
    assert report['complete'] and report['passed'] and report['updates']==0
    assert report['all_native_repack_and_decoded_BF16_word_checks_passed']
    assert report['all65536_scale_words_exact_on_both_architectures']
    assert report['all_grouped_QKV_offsets_and_repeated_KV_exact']
    assert not report['arithmetic_changed'] and not report['owner_or_raw_residency_changed']
    assert not report['GPU_stage_or_model_admitted'] and not report['model_integration_admitted']
    assert report['actual_SFT_FLOPs_credited']==0 and not report['MFU_qualified']
    assert report['checkpoint_identity']==plan['checkpoint_identity']
    assert [(row['physical_gpu'],row['label']) for row in report['records']]==[(g,label) for g in (3,0) for label in LABELS]
    costs=[]
    for row in report['records']:
        assert row['native_CUDA_repack'] and 0<row['peak_Torch_reserved_bytes']<=plan['GPU_cap_bytes']
        n,k=row['shape'];offset=0
        assert len(row['checks'])==(3 if row['label']==LABELS[1] else 1)
        for check in row['checks']:
            assert check['offset']==offset and check['rows']>0 and check['all_BF16_words_exact']
            assert check['words']==check['rows']*k
            offset+=check['rows']
        assert offset==n
        if row['label'].startswith('checkpoint.'):
            t=row['decode_seconds'];native=t['original_raw_decode'];candidate=t['existing_Marlin_decode']
            assert all(math.isfinite(v) and v>0 for v in (native,candidate))
            ratio=candidate/native
            costs.append(dict(physical_gpu=row['physical_gpu'],label=row['label'],ratio=ratio,
                passed=ratio<=plan['maximum_decode_to_raw_cost_ratio']))
        else:assert row['decode_seconds'] is None
    return costs


def closed(directory):
    directory=Path(directory);job=base.read(directory/'job.json');launch=base.read(directory/'launch.json');receipt=base.read(directory/'receipt.json')
    assert base.sha(directory/'job.json')==launch['job_sha256'] and job['source_sha256']==launch['source_sha256']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    assert receipt['reason']=='completed' and receipt['exit_code']==0 and not receipt['timed_out']
    for name,digest in job['source_sha256'].items():assert base.sha(directory/'sources'/digest)==digest,name
    plan_path=job['command'][job['command'].index('--plan')+1]
    plan=base.read(directory/'sources'/job['source_sha256'][plan_path])
    tested=plan['tested_decoder_source'];assert job['source_sha256'][tested['path']]==tested['sha256']
    costs=records(base.read(directory/'worker/result.json'),plan)
    return dict(schema='large_sft_fresh_weight_readout_v1',complete=True,passed=all(row['passed'] for row in costs),
        native_CUDA_repack_and_BF16_word_semantics_passed=True,all_decode_cost_gates_passed=all(row['passed'] for row in costs),
        tested_decoder_source=tested,job=dict(path=str(directory/'job.json'),sha256=base.sha(directory/'job.json')),
        result=dict(path=str(directory/'worker/result.json'),sha256=base.sha(directory/'worker/result.json')),
        costs=costs,maximum_decode_to_raw_cost_ratio=plan['maximum_decode_to_raw_cost_ratio'],
        arithmetic_changed=False,model_memory_admitted=False,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
