"""Tiny synthetic CPU delta calculus and prospective admission checks."""
import copy
import json
import os
from pathlib import Path
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import sft31_saved_delta_operation_resume_20261008 as worker
import sft31_saved_delta_readout_resume_20261008 as reader


def main():
    began = time.monotonic(); assert sorted(os.sched_getaffinity(0)) == [38, 39]
    checks = []
    def check(name, value): assert bool(value), name; checks.append(name)
    def write(path, data): path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    def reject(name, call):
        try: call()
        except (ValueError, AssertionError, KeyError): checks.append(name); return
        raise AssertionError(name + ' admitted')
    check('imports_no_Torch_or_numpy', 'torch' not in sys.modules and 'numpy' not in sys.modules)
    for module in (worker, reader):
        off = subprocess.run([sys.executable, module.__file__], capture_output=True, text=True, check=True)
        check(Path(module.__file__).stem + '_default_off', json.loads(off.stdout) ==
            {'dispatch_allowed': False, 'Torch_imported': False, 'arrays_read': False})
    with tempfile.TemporaryDirectory(prefix='sft31-delta-source-') as temporary:
        tmp = Path(temporary); path = tmp / 'synthetic'; out = path / 'worker'
        (out / 'source_snapshots').mkdir(parents=True); (path / 'sources').mkdir()
        opaque = tmp / 'represented.opaque'; opaque.write_bytes(b'only synthetic represented input hash')
        admission = tmp / 'retained-admission.json'
        write(admission, {'schema': 'sft31_pivot_gQ_gang_readout_v1', 'candidate_target_gQ_pass': True, 'complete_VJP_qualified': False})
        old = reader.read(worker.HERE / 'sft31-pivot-gq-gang-resume-20261008-preparation-v1.json')
        plan = {'schema': 'sft31_saved_delta_operation_plan_v1', 'dispatch_allowed': True,
            **{n: old[n] for n in ('case', 'target', 'cohort', 'policy', 'budget', 'qualification_scope')},
            'delta_contract': {'synthetic': 'source contract'}, 'capture_admission': {'path': str(admission), 'sha256': worker.sha(admission)},
            'retained_context_runtime': str(opaque), 'fixture_sha256': {str(opaque): worker.sha(opaque)}, 'reference_sha256': {},
            'source_sha256': {str(Path(worker.__file__).resolve()): worker.sha(worker.__file__)}}
        prep = tmp / 'prepared.json'; write(prep, {**plan, 'dispatch_allowed': False})
        plan.update(preparation=str(prep), preparation_sha256=worker.sha(prep))
        root = tmp / 'admitted.json'; write(root, plan); digest = worker.sha(root)
        check('worker_root_prospective_admission_pass', worker.admitted(root) == plan)
        for key, value in [('dispatch_allowed', False), ('retained_context_runtime', 'unexpected'), ('policy', {'relaxed': True})]:
            bad = tmp / (key + '.json'); write(bad, {**plan, key: value}); reject('worker_' + key + '_guard', lambda: worker.admitted(bad))
        sources = {**plan['source_sha256'], str(root): digest}; snapshots = {}
        for index, (name, sha) in enumerate(sources.items()): shutil.copyfile(name, path / 'sources' / sha)
        for index, (name, sha) in enumerate(plan['source_sha256'].items()):
            target = out / 'source_snapshots' / str(index); shutil.copyfile(name, target)
            snapshots[name] = {'snapshot': str(target), 'sha256': sha}
        command = [str(worker.ROOT / 'benchmarks/.venv/bin/python'), worker.__file__, '--plan', str(root), '--output', '{output}', '--run']
        job = {'kind': 'diagnostic', 'diagnostic_timing': True, 'gpus': [3], 'cpu_threads': 2, 'worker_threads': 2,
            'max_ram_gib': 8, 'timeout_seconds': 180, 'max_gpu_memory_mib': {'3': 4096}, 'command': command, 'source_sha256': sources}
        write(path / 'job.json', job); expanded = [s.replace('{output}', str(out)) for s in command]
        launch = {'job_sha256': worker.sha(path / 'job.json'), 'source_sha256': sources, 'gpus': [3], 'cores': [0, 1],
            'command': expanded, 'environment': {'CUDA_VISIBLE_DEVICES': worker.UUID, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}}
        receipt = {'gpus': [3], 'command': expanded, 'reason': 'completed', 'exit_code': 0, 'timed_out': False, 'wall_seconds': 5.}
        write(path / 'launch.json', launch); write(path / 'receipt.json', receipt); shutil.copyfile(root, out / 'executed-plan.json')
        runtime = {'schema': 'sft31_saved_delta_operation_result_v1', 'status': 'completed', 'plan_sha256': digest,
            'worker_sha256': worker.sha(worker.__file__), 'target': plan['target'], 'cohort': plan['cohort'], 'delta_contract': plan['delta_contract'],
            'CPU_affinity': [0, 1], 'inherited_leases': [4, 5], 'flags_restored': True, 'new_SDPA_calls': 0,
            'actual_native_CUDA_dP_or_delta_observed': False, 'complete_VJP_qualified': False, 'training_quality': 'UNMEASURED',
            'promotion': False, 'performance_comparison': False, 'wall_seconds': 4., 'peak_RSS_bytes': 1024,
            'max_allocator_reserved_bytes': 2048, 'saved_context_logical_strides': [2097152, 512, 2048, 1], 'source_snapshots': snapshots}
        write(out / 'saved-delta.json', runtime)
        prespec = {'operation_preparation': str(prep), 'operation_preparation_sha256': worker.sha(prep),
            'actual_GPU_job': {'path': str(path), 'manifest_sha256': worker.sha(path / 'job.json'),
                'admitted_plan_path': str(root), 'admitted_plan_sha256': digest}}
        check('full_synthetic_actual_root_archive_runtime_admission', reader.admission(path, prespec)[1] == plan)
        bad = copy.deepcopy(prespec); bad['actual_GPU_job']['manifest_sha256'] = '0' * 64
        reject('wrong_actual_manifest_rejected', lambda: reader.admission(path, bad))
        for key, value in [('new_SDPA_calls', 1), ('actual_native_CUDA_dP_or_delta_observed', True), ('complete_VJP_qualified', True), ('flags_restored', False)]:
            write(out / 'saved-delta.json', {**runtime, key: value}); reject('runtime_' + key + '_rejected', lambda: reader.admission(path, prespec))
        write(out / 'saved-delta.json', runtime)
        write(path / 'receipt.json', {**receipt, 'wall_seconds': 180.0001}); reject('GPU_receipt_cap_rejected', lambda: reader.admission(path, prespec))
        import numpy as np
        arrays = {name: np.zeros(shape, dtype='<u2' if dtype == 'BF16' else '<f4') for name, (dtype, shape) in reader.shapes().items()}
        file = tmp / 'synthetic.safetensors'
        def save():
            entries, offset = {}, 0
            for name, a in arrays.items():
                entries[name] = {'dtype': reader.shapes()[name][0], 'shape': list(a.shape), 'data_offsets': [offset, offset+a.nbytes]}; offset += a.nbytes
            text = json.dumps(entries).encode(); text += b' ' * ((-len(text)) % 8)
            with file.open('wb') as f:
                f.write(struct.pack('<Q', len(text))); f.write(text)
                for a in arrays.values(): f.write(a.tobytes())
        save(); check('all17_BF16_F32_tensor_headers_bytes_finite', len(reader.proof(file)) == 17)
        arrays['saved_output_delta_full_F32'][0, 0, 0] = np.inf; save(); reject('F32_nonfinite_rejected', lambda: reader.proof(file))
        arrays['saved_output_delta_full_F32'][0, 0, 0] = 0; arrays['probability_raw_gQ'][0, 0, 0, 0] = 0x7f80
        save(); reject('BF16_nonfinite_rejected', lambda: reader.proof(file))
        reference = np.full((4, 3, 512), .5); reference[:, 0] = 0; policy = old['policy']
        metric = reader.fixed_metrics(reference, reference.copy(), policy, [8,9,10,11], [0,511,1023])
        check('fixed_original_global_RMS_not_subset', metric['element_budget_pass'] and metric['row_budget_pass']
            and metric['original_global_RMS_anchor'] == .000917340027505093)
        altered = reference.copy(); altered[0, 2, 96] += .015625
        check('unchanged_significant_allfeature_gate', reader.fixed_metrics(reference, altered, policy, [8,9,10,11], [0,511,1023])['element_violations'] == 1)
        altered = reference.copy(); altered[0, 0, 0] = 2 ** -133
        check('unchanged_zero_row_budget', reader.fixed_metrics(reference, altered, policy, [8,9,10,11], [0,511,1023])['zero_reference_row_violations'] == 1)
    import torch
    torch.set_num_threads(2); torch.manual_seed(47)
    h, t, d = 4, 5, 7; rows = torch.tensor([0,2,4])
    q = torch.randn(1,h,t,d); k = torch.randn(1,1,t,d); v = torch.randn(1,1,t,d); g = torch.randn(1,h,t,d)
    scores = q @ k.transpose(-1,-2); mask = torch.arange(t)[:,None] >= torch.arange(t)[None,:]
    p = torch.softmax(scores.masked_fill(~mask, -float('inf')), -1); y = p @ v
    y = y.transpose(1,2).contiguous().transpose(1,2); g = g.transpose(1,2).contiguous().transpose(1,2)
    dp = g[:,:,rows] @ v.transpose(-1,-2)
    got = worker.delta_outputs(torch, p[:,:,rows], dp, k, y, g, rows)
    expected_delta = (g.transpose(1,2).contiguous() * y.transpose(1,2)).sum(-1).transpose(-2,-1).contiguous()
    check('source_style_full_T_delta_mirror_exact', torch.equal(got['saved_output_delta_full_F32'], expected_delta))
    check('two_scalar_delta_contracts_both_retained', torch.equal(got['probability_delta_F32'], (p[:,:,rows]*dp).sum(-1,keepdim=True)))
    for arm in ('probability','saved_output'):
        check(arm+'_singleton_zero_dS_then_gQ', bool((got[arm+'_singleton_semantic_dS_F32'][:,:,0]==0).all())
            and bool((got[arm+'_singleton_semantic_gQ'][:,:,0]==0).all()))
        score = p[:,:,rows]*(dp-got[arm+'_delta_F32']); expected = score @ k
        check(arm+'_raw_local_gQ_operand_order', torch.equal(got[arm+'_raw_gQ_F32'],expected)
            and torch.equal(got[arm+'_raw_gQ'],expected.to(torch.bfloat16)))
        check(arm+'_singleton_only_nonfirst_rows_unchanged', torch.equal(got[arm+'_raw_gQ'][:,:,1:],got[arm+'_singleton_semantic_gQ'][:,:,1:]))
    check('actual_tensors_CPU_no_CUDA', all(x.device.type=='cpu' for x in got.values()) and not torch.cuda.is_initialized())
    elapsed=time.monotonic()-began; rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    check('CPU120s_2GiB_bound',elapsed<=120 and rss<=2*2**30)
    result={'schema':'sft31_saved_delta_CPU_source_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'worker_sha256':worker.sha(worker.__file__),'reader_sha256':worker.sha(reader.__file__),'proof_source_sha256':worker.sha(__file__),
        'wall_seconds':elapsed,'peak_RSS_bytes':rss,'CPU_affinity':sorted(os.sched_getaffinity(0)),'GPU_calls':0,
        'CUDA_initialized':torch.cuda.is_initialized(),'actual_new_candidate_errors_or_inputs_read':False,
        'scope':'Synthetic CPU source-style full-row delta, shared-P/dP VJP orientation and semantic dS handling; mock root/archive/resources admission, mixed17tensor proof, unchanged fixed policy. CPU stand-in does not qualify GPU reductions; no native attention calls or capture tensors loaded.'}
    path=worker.HERE/'sft31-saved-delta-resume-20261008-CPU-proof-v1.json';worker.write(path,result)
    print(json.dumps({'checks':len(checks),'wall_seconds':elapsed,'peak_RSS_bytes':rss,'sha256':worker.sha(path)}))


if __name__=='__main__':main()
