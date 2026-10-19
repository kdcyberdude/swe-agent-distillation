"""CPU comparison of captured common-initialization local gradients and boundaries."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def metric(torch, actual, reference):
    if actual.shape != reference.shape:
        raise ValueError('Matched diagnostic shapes required')
    a, b = actual.double(), reference.double()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('Finite diagnostic values required')
    delta = a-b
    error, norm = float(delta.square().sum()), float(b.square().sum())
    maximum, peak = float(delta.abs().max()), float(b.abs().max())
    relative = (error/norm)**.5 if norm else 0. if not error else None
    scaled = maximum/peak if peak else 0. if not maximum else None
    return dict(relative_L2=relative, max_error_over_reference_peak=scaled,
        original_gradient_caps_pass=relative is not None and relative <= .02 and scaled is not None and scaled <= .20,
        byte_equal=actual.dtype == reference.dtype and torch.equal(actual.contiguous().view(torch.uint8),reference.contiguous().view(torch.uint8)))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diagnostic', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    if not read(a.diagnostic/'result.json')['passed']:
        raise ValueError('Complete actual local diagnostic required')
    pinned = read(a.inputs)['files_sha256']
    if any(sha(Path(name)) != expected for name,expected in pinned.items()):
        raise ValueError('Immutable original diagnostic evidence required')
    cases = {}
    for name in ('native_before','RMS','native_after'):
        folder = a.diagnostic/name
        captures = [read(folder/f'rank{rank}.local-capture.json') for rank in range(6)]
        if not all(row['complete'] and row['hooks_removed'] for row in captures):
            raise ValueError('Complete immutable diagnostic records required')
        cases[name] = dict(captures=captures,
            local=[load_file(str(folder/f'rank{rank}.local-gradients.safetensors')) for rank in range(6)],
            samples=load_file(str(folder/'rank2.decoder-samples.safetensors')),
            reduced=load_file(str(folder/'rank0.gradients.safetensors')),
            result=read(folder/'result.json'))
        case = cases[name]
        for rank in range(6):
            for key,value in case['local'][rank].items():
                record = captures[rank]['records'][key]
                raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
                if (hashlib.sha256(raw).hexdigest() != record['sha256']
                        or list(value.shape) != record['shape'] or str(value.dtype) != record['dtype']):
                    raise ValueError('Actual pre-DDP tensor hash/shape/dtype mismatch')
        digest = hashlib.sha256()
        for index in range(100):
            digest.update(case['reduced'][f'parameter_{index}'].reshape(-1).view(torch.uint8).numpy().tobytes())
        if digest.hexdigest() != case['result']['per_rank'][0]['rows'][1]['gradient_sha256']:
            raise ValueError('Original reduced-gradient hash mismatch')
    comparisons = []
    control = cases['native_before']
    identity = ('inputs_sha256','assignment','example_order','checkpoint_header_sha256',
        'model_config_sha256','checkpoint_bytes','lora_rank','lora_alpha','precision','uuids')
    if any(case['result'][key] != control['result'][key] for case in cases.values() for key in identity):
        raise ValueError('Matching actual objective/model/runtime cohort required')
    for name in ('RMS','native_after'):
        candidate = cases[name]
        gradients, boundaries = [], []
        for rank in range(6):
            for update in (0,1):
                for index in range(100):
                    key = f'update{update}.parameter_{index}'
                    gradients.append(dict(rank=rank,update=update,parameter=index,
                        parameter_name=control['captures'][rank]['records'][key]['parameter_name'],
                        **metric(torch,candidate['local'][rank][key],control['local'][rank][key])))
            before, after = [case['captures'][rank]['records'] for case in (control,candidate)]
            forward_keys = [f'layer{layer}.{field}' for layer in range(35) for field in ('input','PLE','output')
                if f'layer{layer}.{field}' in before]
            backward_keys = [f'layer{layer}.{field}.gradient' for layer in range(34,-1,-1) for field in ('output','input','PLE')
                if f'layer{layer}.{field}.gradient' in before]
            if set(before) != set(after):
                raise ValueError('Matching actual diagnostic boundaries required')
            different = [key for key in forward_keys+backward_keys if before[key]['sha256'] != after[key]['sha256']]
            row = dict(rank=rank,first_forward_raw_hash_difference=next((key for key in forward_keys if key in different),None),
                first_backward_raw_hash_difference=next((key for key in backward_keys if key in different),None),
                different_boundary_hashes=len(different),total_boundary_values=len(forward_keys)+len(backward_keys))
            if rank == 2:
                row['sampled_differences'] = [dict(field=key,**metric(torch,candidate['samples'][key],control['samples'][key]))
                    for key in different]
            boundaries.append(row)
        same_local_different_reduced = []
        for index in range(100):
            key = f'update1.parameter_{index}'
            if all(metric(torch,candidate['local'][rank][key],control['local'][rank][key])['byte_equal'] for rank in range(6)):
                reduced = f'parameter_{index}'
                if not metric(torch,candidate['reduced'][reduced],control['reduced'][reduced])['byte_equal']:
                    same_local_different_reduced.append(index)
        comparisons.append(dict(case=name,local_gradients=gradients,decoder_boundaries=boundaries,
            identical_all6local_but_different_reduced_parameters=same_local_different_reduced))
    reductions = []
    for name,case in cases.items():
        parameters, ideal_norm, actual_norm = [], 0., 0.
        for index in range(100):
            key = f'update1.parameter_{index}'
            local = [row[key] for row in case['local']]
            ideal = sum(value.double() for value in local)/6
            scaled_sum = sum((value.float()/6).to(value.dtype).double() for value in local)
            actual = case['reduced'][f'parameter_{index}']
            ideal_norm += float(ideal.square().sum())
            actual_norm += float(actual.double().square().sum())
            parameters.append(dict(parameter=index,
                versus_FP64_mean_of_actual_local_BF16=metric(torch,actual,ideal),
                versus_FP64_sum_of_separately_BF16_divided_locals=metric(torch,actual,scaled_sum)))
        reported = case['result']['per_rank'][0]['rows'][1]['adapter_grad_norm']
        if not math.isclose(actual_norm**.5,reported,rel_tol=1e-10,abs_tol=1e-12):
            raise ValueError('Independent CPU norm does not reproduce actual original GPU norm')
        reductions.append(dict(case=name, ideal_local_mean_norm=ideal_norm**.5,actual_reduced_norm=actual_norm**.5,
            reported_norm=reported, original_norm_reproduced=True,parameters=parameters))
    report = dict(analysis_complete=True,comparisons=comparisons,reductions=reductions,
        performance_qualified=False,training_quality_qualified=False,
        scope='Raw hash differences are diagnostics, not proof of an error. Local comparisons use identical initialization; FP64 mean isolates reduction error of represented local BF16 gradients and is not a full-model FP64 oracle. Decoder magnitude comparisons use512sampled rows on rank2. CPU capture synchronization may change scheduling. All original .02/.20 gradient caps are reported without relaxation.')
    if any(sha(Path(name)) != expected for name,expected in pinned.items()):
        raise ValueError('Original diagnostic evidence changed during analysis')
    report['evidence_manifest_sha256'] = sha(a.inputs)
    (a.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
