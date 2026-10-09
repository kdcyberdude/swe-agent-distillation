"""Independent CPU proof readout; no CUDA/full weights/model construction."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_runtime(record, physical_gpu, uuid):
    assert record['status'] == 'component_assessed'
    assert record['physical_gpu'] == physical_gpu and record['UUID'] == uuid
    assert record['SM'] == ({0: [12, 0], 2: [8, 9]}[physical_gpu])
    assert record['precision_restored'] and record['full_model_loaded'] is False
    assert record['performance_claim'] is False and record['density_gate_changed'] is False
    assert record['peak_reserved_bytes'] <= 2048 * 2**20
    for name, stage in record['variants'].items():
        assert stage['precision_flags'] == ([False, True, True, True] if name == 'native_BF16_eager' else [False]*4)
        if name == 'optimized_SDPA' and stage['status'] == 'unavailable':
            assert stage['error']; continue
        assert stage['status'] == 'assessed' and stage['actual_kernels']
        if name == 'optimized_SDPA':
            assert any('flash' in kernel.lower() or 'fmha' in kernel.lower() for kernel in stage['actual_kernels']), 'No optimized CUDA kernel evidence'


def compare_report(observed, recomputed):
    if isinstance(observed, dict):
        assert observed.keys() == recomputed.keys()
        for key in observed: compare_report(observed[key], recomputed[key])
    elif isinstance(observed, list):
        assert len(observed) == len(recomputed)
        for x, y in zip(observed, recomputed): compare_report(x, y)
    elif isinstance(observed, float):
        assert math.isclose(observed, recomputed, rel_tol=2e-12, abs_tol=1e-15)
    else: assert observed == recomputed


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--jobs', type=Path, nargs=2, required=True)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args(); start = time.monotonic()
    import os
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) == 2
    import torch
    from safetensors.torch import load_file
    from e2b_attention_candidate_v1_math import reference, assess
    from e2b_actor_density_v1 import UUIDS
    torch.set_num_threads(2)
    records = []; references_checked = False; inputs = None; math_reference = None
    for job in args.jobs:
        manifest = json.loads((job/'job.json').read_text()); launch = json.loads((job/'launch.json').read_text())
        receipt = json.loads((job/'receipt.json').read_text()); record = json.loads((job/'worker/attention-candidate.json').read_text())
        assert receipt['exit_code'] == 0 and not receipt['timed_out']
        assert manifest['source_sha256'] == launch['source_sha256']
        for digest in set(manifest['source_sha256'].values()): assert sha(job/'sources'/digest) == digest
        gpu = manifest['gpus'][0]; assert manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [gpu]
        assert manifest['label'] == job.name and launch['uuids'] == [UUIDS[gpu]]
        assert launch['environment']['CUDA_VISIBLE_DEVICES'] == UUIDS[gpu]
        assert launch['cores'] == record['queue_CPU_affinity'] and len(launch['cores']) == 4
        validate_runtime(record, gpu, UUIDS[gpu])
        plan_path = Path(receipt['command'][receipt['command'].index('--plan')+1])
        assert sha(plan_path) == record['plan_sha256'] == manifest['source_sha256'][str(plan_path)]
        plan = json.loads(plan_path.read_text()); assert record['torch_git_version'] == plan['torch_git_version']
        assert plan['geometry']['is_causal_API'] is False and plan['geometry']['eligible_keys'] == list(range(122))
        assert plan['geometry']['scale'] == 1. and plan['geometry']['attention_softcap'] is None
        assert plan['source_sha256'].items() <= manifest['source_sha256'].items()
        assert sha(plan['operands']) == manifest['source_sha256'][plan['operands']]
        assert sha(plan['reference']) == plan['reference_sha256'] == manifest['source_sha256'][plan['reference']]
        if not references_checked:
            inputs = load_file(plan['operands'], device='cpu'); saved = load_file(plan['reference'], device='cpu')
            q, k, v = [inputs[n].permute(1,0,2).contiguous() for n in ('Q16','K16','V16')]
            g = (torch.randn(q.shape, generator=torch.Generator().manual_seed(7))/16).to(torch.bfloat16)
            assert torch.equal(g, saved['upstream16'])
            assert hashlib.sha256(g.view(torch.uint8).numpy().tobytes()).hexdigest() == plan['upstream']['tensor_sha256']
            refs, magnitudes, bounds = reference(q,k,v,g); math_reference = (refs,magnitudes,bounds)
            for prefix, values in zip(('reference.','magnitude.','bound.'), math_reference):
                for key, value in values.items(): torch.testing.assert_close(value,saved[prefix+key],rtol=1e-12,atol=1e-15)
            references_checked = True; first_plan = plan
        else: assert plan == first_plan
        raw_path = Path(record['proof']); assert sha(raw_path) == record['proof_sha256']
        raw = load_file(str(raw_path),device='cpu'); corroborated={}
        refs,magnitudes,bounds=math_reference
        for name, stage in record['variants'].items():
            if stage['status'] != 'assessed': corroborated[name]={'status':stage['status'],'error':stage['error']}; continue
            assert sha(stage['trace']) == stage['trace_sha256']
            events=json.loads(Path(stage['trace']).read_text())['traceEvents']
            kernels=sorted({event['name'] for event in events if event.get('cat')=='kernel'})
            # Profiler.events includes the explicitly named GPU annotation as
            # a CUDA event; corroborate real kernels against category=kernel.
            reported=set(stage['actual_kernels']); annotation=name+'_forward_backward'
            assert reported-{annotation} <= set(kernels)
            if annotation in reported:
                assert any(event.get('name')==annotation and event.get('cat')=='gpu_user_annotation' for event in events)
            metrics={}
            for n in ('Y','gQ','gK','gV'):
                tensor=raw[name+'.'+n]; assert tensor.dtype==torch.bfloat16 and tensor.shape==refs[n].shape
                metrics[n]=assess(tensor,refs[n],magnitudes[n],bounds[n]); compare_report(stage['metrics'][n],metrics[n])
            aware=all(m['cancellation_aware_pass'] for m in metrics.values())
            assert aware == stage['all_forward_backward_cancellation_aware_pass']
            same_capture=bool(torch.equal(raw[name+'.Y'],inputs['native_eager_Y16'].transpose(0,1)))
            if name=='native_BF16_eager': assert same_capture==stage['same_capture_forward_bytes']
            corroborated[name]={'status':'independently_assessed','all_signals_cancellation_aware_pass':aware,
                'all_signals_original_strict_pass':all(m['strict_original_pass'] for m in metrics.values()),
                'same_native_capture_forward_bytes_diagnostic':same_capture,'metrics':metrics,'actual_kernels':kernels}
        records.append({'physical_gpu':gpu,'SM':record['SM'],'GPU_name':record['GPU_name'],'variants':corroborated,
            'worker_diagnostic_seconds':record['worker_seconds'],'queue_wall_seconds':receipt['wall_seconds'],
            'source_pins_verified':len(manifest['source_sha256']),'source_sha256':{str(p):sha(p) for p in
                (job/'job.json',job/'launch.json',job/'receipt.json',job/'worker/attention-candidate.json',raw_path)}})
    assert {r['physical_gpu'] for r in records}=={0,2}
    sm89=next(r for r in records if r['physical_gpu']==2)
    choices=[(max(m['relative_RMSE'] for m in s['metrics'].values()),name) for name,s in sm89['variants'].items()
        if name!='native_BF16_eager' and s.get('all_signals_cancellation_aware_pass')]
    selected=min(choices)[1] if choices else None
    report={'schema':'e2b_attention_candidate_independent_readout_v1','records':records,'reference_recomputed':True,
        'reader_source_sha256':{str(Path(__file__).resolve()):sha(__file__),
            str(Path(__file__).with_name('e2b_attention_candidate_v1_math.py')):sha(Path(__file__).with_name('e2b_attention_candidate_v1_math.py'))},
        'selected_SM89_operation_candidate':selected,'selection_rule':'Only all-four-signal aware element/row-qualified branches; minimum worst-signal relativeRMSE ranks qualified candidates, not a substitute for gates.',
        'strict_failures_preserved':True,'cancellation_bound_proved_for_CUDA_library':False,
        'scope':'One fixed represented post-RoPE last query with122keys,8:1GQA, identical synthetic prespecified upstream. Forward/backward component evidence, compact layout. No serving/fullmodel/quality or performance claim.',
        'next_stage':'If a SM89 branch qualifies, root may admit one native-only fixed123-token density replay reusing actor32IDs/scores and originalcheckpoint/defaultbodyprecision. No server restart or full35 diagnostic.',
        'density_or_training_quality_admission':False,'CPU_seconds':time.monotonic()-start}
    with args.output.open('x') as stream: json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'output':str(args.output),'selected_SM89_operation_candidate':selected}))


if __name__=='__main__':main()
