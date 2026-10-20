"""Independently close the two fixed near32K three-query operation attempts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
BACKENDS = ('native', 'query3_M32')
STATES = {'warm', 'evicted_256MiB'}
LABELS = ['native_guard_q'+str(c) for c in (1,2,4,5)] + ['near32k_q3_contexts'+str(c) for c in (64,80,128)] + ['ragged_causal_boundaries','finite_negative_scores']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_inputs(expected):
    assert all(sha(Path(path)) == digest for path, digest in expected.items())


def same(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            same(a, b)
    elif type(left) is float:
        assert math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-14)
    else:
        assert left == right


def timing_ratios(row):
    assert set(row['timings']) == {'eager', 'cuda_graph'}
    ratios = {}
    for mode, backends in row['timings'].items():
        assert set(backends) == set(BACKENDS)
        medians = {}
        for backend, states in backends.items():
            assert set(states) == STATES
            medians[backend] = {}
            for state, values in states.items():
                assert len(values) == 10
                assert all(math.isfinite(x[key]) and x[key] > 0
                           for x in values for key in ('GPU_ms', 'wall_ms'))
                medians[backend][state] = statistics.median(x['GPU_ms'] for x in values)
        same(medians, row['medians'][mode])
        ratios[mode] = {state: medians['native'][state] / medians['query3_M32'][state]
                        for state in sorted(STATES)}
    return ratios


def numeric_worker():
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from inference_adk_qat_attention_numeric import reference
    from inference_adk_qat_attention_probe import sha
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_numeric import error_metrics
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    capture,output=Path('/capture'),Path('/results')
    artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir() if p.is_file()}
    manifest=read(capture/'manifest.json')
    assert sha(capture/'projection_inputs.safetensors')==manifest['tensor_file_sha256']
    name,metadata=next((n,m) for n,m in manifest['attention'].items() if m['sliding_window'][0]==-1)
    with safe_open(capture/'projection_inputs.safetensors',framework='pt',device='cpu') as stream:
        q,k,v=[stream.get_tensor(name+'.'+part) for part in ('q','k','v')]
    n=len(k);assert n==31485
    tail=torch.arange(n-64,n)
    fresh=reference(q,k,v,tail,metadata)
    saved_reference=load_file(output/'tail_FP64.safetensors')
    assert torch.equal(saved_reference['rows'],tail)
    assert torch.allclose(saved_reference['FP64'],fresh,rtol=1e-12,atol=1e-12)
    samples=load_file(output/'sampled_outputs.safetensors')
    cases=[json.loads(line) for line in (output/'cases.jsonl').read_text().splitlines()]
    labels=['native_guard_q'+str(c) for c in (1,2,4,5)]
    labels += ['near32k_q3_contexts'+str(c) for c in (64,80,128)]
    labels += ['ragged_causal_boundaries','finite_negative_scores']
    assert [r['label'] for r in cases]==labels[:len(cases)]
    def same(left,right):
        if isinstance(left,dict):
            assert left.keys()==right.keys()
            for key in left:same(left[key],right[key])
        elif isinstance(left,(list,tuple)):
            assert len(left)==len(right)
            for a,b in zip(left,right,strict=True):same(a,b)
        elif type(left) is float:
            assert math.isclose(left,right,rel_tol=1e-10,abs_tol=1e-14)
        else:
            assert left==right
    checked=[]
    for row in cases:
        label=row['label']
        if label.startswith('native_guard_q'):
            count=int(label.removeprefix('native_guard_q'))
            lengths=[n-64+count+i%(65-count) for i in range(8)]
            rows=torch.tensor([r for length in lengths for r in range(length-count,length)])
            expected=fresh[rows-(n-64)]
        elif label.startswith('near32k_q3_contexts'):
            contexts=int(label.removeprefix('near32k_q3_contexts'))
            lengths=[n-61+i%62 for i in range(contexts)]
            rows=torch.tensor([r for length in lengths for r in range(length-3,length)])
            expected=fresh[rows-(n-64)]
        elif label=='ragged_causal_boundaries':
            lengths=[17,18,31,32,33,255,256,257];counts=[1,3,2,1,3,2,1,3]
            rows=torch.tensor([r for length,count in zip(lengths,counts,strict=True) for r in range(length-count,length)])
            expected=reference(q,k,v,rows,metadata)
        else:
            expected=torch.ones((3,4096),dtype=torch.float64)
        errors,identical={},{}
        for mode in ('eager','cuda_graph'):
            values={backend:samples[label+'.'+mode+'.'+backend] for backend in ('native','query3_M32')}
            assert row['all_full_outputs_finite'] and row['own_graph_eager_words_exact']
            assert all(bool(torch.isfinite(value).all()) for value in values.values())
            if mode == 'cuda_graph':
                assert all(torch.equal(value.view(torch.int16),samples[label+'.eager.'+backend].view(torch.int16))
                           for backend,value in values.items())
            assert all(x.dtype==torch.bfloat16 and x.shape==expected.shape for x in values.values())
            errors[mode]={backend:metrics(expected,x) for backend,x in values.items()}
            errors[mode]['candidate_to_native']=error_metrics(values['native'].double(),values['query3_M32'])
            identical[mode]=torch.equal(values['native'],values['query3_M32'])
        same(errors,row['errors']);assert identical==row['native_bit_equality_diagnostic']
        passed=all(errors[mode][backend]['passed'] for mode in errors for backend in ('native','query3_M32'))
        passed &= all(errors[mode]['candidate_to_native']['normalized_RMS_error']<=.015625 for mode in errors)
        assert bool(passed)==row['passed']
        ratios={}
        if row['timings']:
            assert set(row['timings']) == {'eager','cuda_graph'}
            assert all(set(backends) == {'native','query3_M32'} and all(set(states) == {'warm','evicted_256MiB'} for states in backends.values()) for backends in row['timings'].values())
            assert passed and label.startswith('near32k_q3_contexts')
            for mode,backends in row['timings'].items():
                medians={}
                for backend,states in backends.items():
                    medians[backend]={}
                    for state,values in states.items():
                        assert len(values)==10 and all(math.isfinite(x[k]) and x[k]>0 for x in values for k in ('GPU_ms','wall_ms'))
                        medians[backend][state]=statistics.median(x['GPU_ms'] for x in values)
                        assert medians[backend][state]==row['medians'][mode][backend][state]
                ratios[mode]={state:medians['native'][state]/medians['query3_M32'][state] for state in medians['native']}
        checked.append(dict(label=label,passed=bool(passed),errors=errors,bit_equal=identical,native_over_candidate_GPU_ratio=ratios))
    complete=output/'results.json'
    if complete.exists():
        result=read(complete);assert result['cases']==cases
        assert result['sampled_outputs_sha256']==sha(output/'sampled_outputs.safetensors')
        assert result['tail_FP64_sha256']==sha(output/'tail_FP64.safetensors')
        assert result['passed']==(len(cases)==9 and all(r['passed'] for r in checked))
    assert not torch.cuda.is_initialized()
    return dict(raw_artifacts=artifacts,numerical_samples_rederived=True,fresh_FP64_tail_agrees=True,cases=checked,
        complete_numerical_gate_passed=len(cases)==9 and all(r['passed'] for r in checked),
        torch_version=torch.__version__,CUDA_initialized=False,
        scope='Fresh pinned-image CPU FP64 from the original represented BF16 Q/K/V, all valid KV, unchanged tolerances. Every saved output metric, bit diagnostic and available10-sample timing median rederived. No GPU kernels, model, serving or task accuracy qualification.')


def close(output):
    from gpu_queue import UUIDS
    ROOT = Path(__file__).resolve().parents[2]
    BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
    PREP = BASE / 'preparation/query3_M32_v502_cache'
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    output.mkdir(parents=True, exist_ok=False)
    retained = []
    # Retain both terminal attempts before running a numerical audit of either.
    for arch in ('sm120', 'sm89'):
        manifest = read(PREP / f'{arch}_job.json')
        queue = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']
        receipt = read(queue / 'receipt.json')
        assert read(queue / 'job.json') == manifest
        specpath = PREP / f'{arch}_spec.json'
        assert sha(specpath) == manifest['source_sha256'][str(specpath)]
        spec = read(specpath)
        runtime = {path: digest for path, digest in spec['source_sha256'].items()
                   if not Path(path).is_relative_to(ROOT)}
        assert len(runtime) == 2 and runtime == manifest['runtime_inputs_sha256']
        verify_inputs(runtime)
        if (queue / 'launch.json').exists():
            launch = read(queue / 'launch.json')
            assert launch['source_sha256'] == manifest['source_sha256']
            assert launch['gpus'] == manifest['gpus']
            assert launch['uuids'] == [UUIDS[spec['gpu']]]
        record = BASE / f'runs_query3_M32_{arch}_v502_cache'
        record.mkdir(exist_ok=False)
        for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt'):
            if (queue / name).exists():
                shutil.copyfile(queue / name, record / name)
        for folder, target in [('sources', 'source_snapshots'), ('worker', 'worker')]:
            if (queue / folder).exists():
                shutil.copytree(queue / folder, record / target)
        for digest in set(manifest['source_sha256'].values()):
            assert sha(queue / 'sources' / digest) == digest
        raw = Path(spec['work']) / 'results'
        if raw.exists():
            original_results = record / 'original_results'
            original_results.mkdir()
            for path in raw.iterdir():
                if path.is_file() and path.suffix != '.safetensors':
                    shutil.copyfile(path, original_results / path.name)
                    assert sha(path) == sha(original_results / path.name)
        retained.append((arch, spec, manifest, receipt, record, raw))
    reports = []
    for arch, spec, manifest, receipt, record, raw in retained:
        numeric = None
        if raw.exists():
            container = 'e2b-query3-close-' + arch + '-' + str(os.getpid())
            command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--name', container,
                '--network=none', '--read-only', '--cap-drop=ALL', '--cpus=1', '--memory=6g',
                '--memory-swap=6g', '--pids-limit=128', '--tmpfs', '/tmp:rw,size=256m',
                '--cpuset-cpus=' + str(min(os.sched_getaffinity(0))),
                '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
                '-e', 'PYTHONPATH=/code', '-e', 'PYTHONDONTWRITEBYTECODE=1',
                '-e', 'OMP_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1',
                '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
                '--mount', f'type=bind,src={raw},dst=/results,readonly',
                '--mount', f'type=bind,src={spec["capture"]},dst=/capture,readonly',
                '--entrypoint=/usr/bin/python3', IMAGE,
                '-B', '/code/' + Path(__file__).name, '--worker']
            try:
                process = subprocess.run(command, capture_output=True, text=True, timeout=180)
            finally:
                subprocess.run(['docker', 'rm', '-f', container], capture_output=True, timeout=15)
            (record / 'numeric_CPU_stdout.txt').write_text(process.stdout)
            (record / 'numeric_CPU_stderr.txt').write_text(process.stderr)
            (record / 'numeric_CPU_launch.json').write_text(json.dumps(dict(command=command,
                exit_code=process.returncode), indent=2) + '\n')
            process.check_returncode()
            numeric = json.loads(process.stdout.splitlines()[-1])
            (record / 'raw_output_manifest.json').write_text(json.dumps(numeric['raw_artifacts'], indent=2) + '\n')
        result = read(raw / 'results.json') if (raw / 'results.json').exists() else None
        if result:
            assert result['GPU_UUID'] == UUIDS[spec['gpu']]
        passed = bool(receipt.get('exit_code') == 0 and receipt.get('reason') == 'completed'
            and not receipt.get('timed_out', False) and not receipt.get('resource_violation')
            and result and result['passed'] and numeric and numeric['complete_numerical_gate_passed'])
        ratios = [r['native_over_candidate_GPU_ratio']['cuda_graph'][state]
                  for r in [case for case in numeric['cases'] if case['label'].startswith('near32k_q3_contexts')] for state in sorted(STATES)] if passed else []
        report = dict(architecture=arch, source_pins_verified=len(manifest['source_sha256']),
            original_GPU_receipt=receipt, operation_numerical_passed=passed, numerical_CPU=numeric,
            original_native_graph_ratios=ratios,
            predeclared_10percent_gate_passed=bool(passed and len(ratios) == 6 and min(ratios) >= 1.10),
            shortlisted_context_counts=[int(case['label'].removeprefix('near32k_q3_contexts')) for case in numeric['cases'] if case['label'].startswith('near32k_q3_contexts') and min(case['native_over_candidate_GPU_ratio']['cuda_graph'].values()) >= 1.10] if passed else [],
            whole_model_trial_admitted=False, useful_MFU_qualified=False, task_quality_qualified=False,
            raw_tensor_bytes_retained_on_Alex=True, closure_source_sha256=sha(Path(__file__)))
        (record / 'closed_audit_v502_cache.json').write_text(json.dumps(report, indent=2) + '\n')
        reports.append(report)
    combined = dict(per_architecture=reports, source_sha256=sha(Path(__file__)),
                    scope='Original component numerical/performance gates only; all failures retained. No serving or goal promotion.')
    (PREP / 'closed_operations_v502_cache.json').write_text(json.dumps(combined, indent=2) + '\n')
    (output / 'completion.json').write_text(json.dumps(dict(completed=True,
        report=str(PREP / 'closed_operations_v502_cache.json')), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(numeric_worker()))
    else:
        close(args.output)
