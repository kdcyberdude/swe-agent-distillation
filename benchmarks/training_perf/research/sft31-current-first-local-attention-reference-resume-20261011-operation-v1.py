"""Default-off same-represented-input GF/native32/FP32 diagnostic operation."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import textwrap
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-first-local-attention-reference-resume-20261011-'
ENTRY = Path(__file__).resolve()
PREP = HERE / (PREFIX + 'preparation-v1.json')
QUALIFICATION = dict(numerical=False, training_quality=False, performance=False, gain=False)


def require(ok, message):
    if not ok: raise ValueError(message)


def small(ref, cap=2**20):
    path = Path(ref['path'])
    require(set(ref) == {'path','bytes','sha256'} and path.is_absolute() and path.resolve() == path
            and not path.is_symlink() and path.is_file() and path.stat().st_size == ref['bytes'] <= cap,
            'Canonical bounded pinned metadata before read')
    raw = path.read_bytes()
    require(len(raw) == ref['bytes'] and hashlib.sha256(raw).hexdigest() == ref['sha256'], 'Exact metadata content')
    result = json.loads(raw)
    require(type(result) is dict, 'Metadata object')
    return result


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def admission(path, digest, output):
    path = Path(path)
    require(path.is_absolute() and path.resolve() == path and path.is_file() and not path.is_symlink()
            and path.stat().st_size <= 2**20, 'Canonical root plan before read')
    raw = path.read_bytes(); require(hashlib.sha256(raw).hexdigest() == digest, 'Externally supplied root plan SHA')
    plan = json.loads(raw)
    require(type(plan) is dict and plan['schema'] == 'sft31_root_admitted_first_local_attention_operation_v1'
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and plan['worker'] == dict(path=str(ENTRY), bytes=ENTRY.stat().st_size,
                sha256=hashlib.sha256(ENTRY.read_bytes()).hexdigest()), 'Exact root worker identity and explicit opt-in')
    prep = small(plan['preparation'])
    require(plan['preparation']['path'] == str(PREP) and prep['default_off'] is True
            and prep['dispatch_allowed'] is False and plan['contract'] == prep['operation_contract'], 'Frozen operation contract')
    review, cost, authority = (small(plan[key]) for key in ('source_review','cost','current_authority'))
    require(review['source_review_passed'] is True and review['blockers'] == []
            and review['reviewed_source_sha256'] == prep['source_sha256']
            and cost['approved'] is True and cost['contract'] == prep['operation_contract']
            and authority['root_authorized'] is True and authority['job_label'] == plan['job_label']
            and authority['worker'] == plan['worker'] and authority['cost'] == plan['cost']
            and authority['GPU_physical'] in (4,5) and authority['GPU_UUID'] == plan['GPU_UUID']
            and authority['excluded_GPU6'] is True and authority['exclusive_pair_screen'] is True,
            'Separately issued source/cost/current-owner/lease authority, no historical owner reuse')
    require(Path('/proc/sys/kernel/random/boot_id').read_text().strip() == authority['boot_id']
            and os.environ['CUDA_VISIBLE_DEVICES'] == plan['GPU_UUID']
            and all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
            and os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8', 'Fresh boot/queue/single-device/thread/precision preflight')
    canonical = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / plan['job_label'] / 'worker'
    require(Path(output) == canonical and canonical.resolve() == canonical and not canonical.is_symlink(), 'Exact admitted output')
    require(not (canonical/'attention-operation.json').exists() and not (canonical/'attention-operation-failure.json').exists(), 'No repeated failed/finished operation')
    job_path=canonical.parent/'job.json'
    require(job_path.is_file() and not job_path.is_symlink() and job_path.stat().st_size <= 2**20, 'Actual canonical queue manifest before framework')
    job=json.loads(job_path.read_bytes())
    expected_sources={**prep['source_sha256'],plan['preparation']['path']:plan['preparation']['sha256'],str(path):digest,
        **{plan[k]['path']:plan[k]['sha256'] for k in ('source_review','cost','current_authority','capture_metadata','capture_metadata_closure')}}
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ENTRY),'--run','--plan',str(path),'--plan-sha',digest,'--output',str(canonical)]
    require(job['label']==plan['job_label'] and job['kind']=='diagnostic' and job['diagnostic_timing'] is True
            and job['gpus']==[authority['GPU_physical']] and job['cpu_threads']==job['worker_threads']==1
            and job['max_ram_gib']==4 and job['timeout_seconds']==240
            and job['max_gpu_memory_mib']=={str(authority['GPU_physical']):4096}
            and job['source_sha256']==expected_sources
            and [s.replace('{output}',str(canonical)) for s in job['command']]==command
            and [str(ENTRY),*sys.argv[1:]]==command[1:], 'Exact actual queue command/source/resource contract')
    total = 0
    for name, sha in prep['source_sha256'].items():
        p = Path(name); st = p.stat(); require(p.is_file() and not p.is_symlink() and p.resolve() == p
            and st.st_size <= 16*2**20 and total + st.st_size <= 128*2**20, 'Bounded exact source closure')
        data = p.read_bytes(); total += len(data)
        require(hashlib.sha256(data).hexdigest() == sha and p.stat().st_mtime_ns == st.st_mtime_ns, 'Current pinned source content')
    density=module(HERE/'e2b_actor_density_v1.py','inherited_direct_queue_lease_guard')
    density.inherited_leases((authority['GPU_physical'],))
    row = small(plan['capture_metadata'])
    require(row['schema'] == 'sft31_current_first_local_attention_capture_v1' and row['selected'] is True
            and row['target_original_example_index'] == 4 and row['actual_productive_updates'] == 1
            and row['phases'] == ['forward','backward'] * 2 and row['window'] == 1024 and row['scale'] == 1.0
            and row['GQA_groups'] == 2 and row['same_forward_saved_QKV_VJP'] is True
            and row['captured_tensor_bytes'] == 319881216
            and row['capture_observer_source_sha256'] == prep['source_sha256'][str(HERE/(PREFIX+'observer-v1.py'))]
            and row['payload'] == plan['capture_payload'], 'Actual new represented inputs; old1924 fixture excluded')
    closure = small(plan['capture_metadata_closure'])
    require(closure['schema'] == 'sft31_current_first_local_attention_capture_metadata_closure_v1'
            and closure['passed'] is True and closure['arm'] == row['arm'] and closure['selected_rank'] == row['rank']
            and closure['actual_productive_updates'] == 1 and closure['components'] == 16
            and closure['numerical_qualified'] is False, 'Source/runtime/cleanup closure separately required by root authority')
    ref = plan['capture_payload']; p = Path(ref['path'])
    require(p.is_absolute() and p.resolve() == p and not p.is_symlink() and p.is_file()
            and p.stat().st_size == ref['bytes'] <= 384*2**20, 'Bounded canonical weights-free snapshot before payload read')
    return plan, row


def native_result(torch, native, backend, q, k, v, go, strict):
    """Reuse exact inherited strict flag seam; reverse partial additions stay intact."""
    counts = dict(entered=0, returned=0)
    @contextmanager
    def region():
        require(strict.flags(torch) == [False]*5, 'Native False5 before nested gradient')
        counts['entered'] += 1
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
            yield
            counts['returned'] += 1
        finally:
            torch.use_deterministic_algorithms(False, warn_only=False)
            require(strict.flags(torch) == [False]*5, 'Native False5 before FP32 partial additions')
    cls = backend._ReleasedInputsBackward
    old = cls.backward
    source = inspect.getsource(old)
    changed = strict.instrument(source)
    namespace = {**vars(backend), '_strict_attention_backward_region': region}
    exec(compile(textwrap.dedent(changed), str(ENTRY)+':exact_inherited_nested_flag_seam', 'exec'), namespace)
    cls.backward = staticmethod(namespace['backward'].__func__)
    try:
        torch.use_deterministic_algorithms(False, warn_only=False)
        descriptor = SimpleNamespace(sliding_window=1024, num_key_value_groups=2, is_causal=True)
        mask = native.TrainingMask(1627,1024)
        with torch.enable_grad():
            Q,K,V = (x.detach().requires_grad_() for x in (q,k,v))
            Y,_ = backend.tiled_attention_forward(descriptor,Q,K,V,mask,dropout=0.0,scaling=1.0,is_causal=True)
            gradients = torch.autograd.grad(Y,(Q,K,V),go)
        require(counts == dict(entered=2,returned=2), 'Two original query chunks, nested flag restores')
        return dict(Y=Y.detach(), **dict(zip(('gQ','gK','gV'),gradients))), counts
    finally:
        cls.backward = staticmethod(old)
        torch.use_deterministic_algorithms(False, warn_only=False)


def run_operation(torch, values, gf, native32, native, reference, strict):
    """No training/framework entry here; caller earns source/current-input authority."""
    result = []
    for layer in (0,1):
        q,k,v,go = (values[f'layer{layer}.{n}'].cuda() for n in ('Q','K','V','gO'))
        require(tuple(q.shape) == (1,32,1627,256) and tuple(k.shape) == tuple(v.shape) == (1,16,1627,256)
                and tuple(go.shape) == (1,1627,32,256) and all(t.dtype == torch.bfloat16 for t in (q,k,v,go)), 'Exact captured local shape/dtype')
        torch.use_deterministic_algorithms(True, warn_only=False)
        core = gf.create(torch, enabled=True)
        current = dict(Y=core.forward(q,k,v,1024))
        current.update(zip(('gQ','gK','gV'), core.vjp(q,k,v,go,1024)))
        ideal = reference.reference(torch,q,k,v,go,1024,1.0)
        # Exactly the frozen native registry function, resident32 backward class and
        # original native efficient-attention common forward. No manual-gQ hybrid.
        backend = native32.create(native,32)
        original, native_regions = native_result(torch,native,backend,q,k,v,go,strict)
        row = dict(layer=layer, window=1024, scale=1.0, identical_inputs_and_incoming=True,
            current_GF_vs_FP32={}, native_replica32_vs_FP32={}, current_vs_captured={}, native_vs_current={},
            current_ledger=dict(core.ledger), FP32_probability_rows=ideal['probability_rows'], native_strict_regions=native_regions)
        for name in ('Y','gQ','gK','gV'):
            row['current_GF_vs_FP32'][name] = reference.errors(torch,current[name],ideal[name])
            row['native_replica32_vs_FP32'][name] = reference.errors(torch,original[name],ideal[name])
            row['native_vs_current'][name] = reference.errors(torch,original[name],current[name])
            captured = values[f'layer{layer}.{name}'].cuda()
            row['current_vs_captured'][name] = dict(exact=torch.equal(current[name],captured),
                **reference.errors(torch,current[name],captured))
        row['same_GPU_captured_repeat_is_required_for_attribution'] = True
        row['reference_scope'] = ideal['scope']
        result.append(row)
        del q,k,v,go,original,current,ideal,core,captured
    return result


def run(path, digest, output):
    plan, capture = admission(path,digest,output)
    output = Path(output); report = dict(schema='sft31_first_local_attention_operation_diagnostic_v1', qualification=QUALIFICATION)
    torch_object = None
    prior_flags = None
    signal.alarm(240)
    try:
        # One payload read/hash; decoding uses these same bytes, no old466MB read.
        ref = plan['capture_payload']; p = Path(ref['path']); before = p.stat()
        data = p.read_bytes()
        require(len(data) == ref['bytes'] and hashlib.sha256(data).hexdigest() == ref['sha256']
                and (p.stat().st_dev,p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns)
                    == (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns), 'Single new snapshot read/hash and stable identity')
        import torch
        torch_object = torch
        prior_flags = [torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction]
        from safetensors.torch import load
        require(torch.cuda.device_count() == 1, 'One root-leased physical card')
        props = torch.cuda.get_device_properties(0)
        require(str(props.uuid).lower().removeprefix('gpu-') == plan['GPU_UUID'].lower().removeprefix('gpu-'), 'Actual runtime UUID')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        values = load(data); del data
        require(set(values) == {f'layer{n}.{c}' for n in (0,1) for c in ('Q','K','V','Y','gO','gQ','gK','gV')}
                and all(torch.isfinite(x).all().item() for x in values.values()), 'All16 finite new components')
        adapters = ROOT/'grpo_workstation_lab/adapters'; sys.path.insert(0,str(adapters))
        import gemma_tiled_efficient_training_v8 as native
        gf = module(HERE/'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py','held_same_input_GF')
        native32 = module(HERE/'sft31-current-GPU-resident-backward-resume-20261010-candidate-v1.py','held_same_input_native32')
        reference = module(HERE/(PREFIX+'reference-v1.py'),'held_FP32_reference')
        strict = module(HERE/'sft31-current-raw-q59-localization-resume-20261010-strict-backward-helper-v1.py','frozen_nested_flag_instrument')
        report.update(cases=run_operation(torch,values,gf,native32,native,reference,strict),
            GPU_UUID=plan['GPU_UUID'], GPU_name=props.name, capture_metadata=plan['capture_metadata'],
            capture_payload=ref, independent_payload_hash=True, new_payload_read_passes=1,
            timing_scope='No performance comparison; diagnostic memory/copy/reference traffic changes timing.',
            status='ATTENTION_DIAGNOSTIC_COMPLETE_ALL_QUALIFICATION_HELD')
        torch.cuda.synchronize(); report['peak_GPU_allocated_bytes'] = torch.cuda.max_memory_allocated()
        require(report['peak_GPU_allocated_bytes'] <= 4*2**30, '4GiB diagnostic allocator cap; actual fit previously unknown')
        encoded = (json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
        require(len(encoded) <= 2**20, '1MiB diagnostic report cap')
        with (output/'attention-operation.json').open('xb') as handle: handle.write(encoded)
    except BaseException as error:
        report.update(status='FAILED_ATTENTION_DIAGNOSTIC', primary_error=type(error).__name__+': '+str(error))
        with (output/'attention-operation-failure.json').open('x') as handle: json.dump(report,handle,allow_nan=False)
        raise
    finally:
        if torch_object is not None and prior_flags is not None:
            torch_object.use_deterministic_algorithms(prior_flags[0], warn_only=prior_flags[1])
            torch_object.backends.cuda.matmul.allow_tf32 = prior_flags[2]
            torch_object.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prior_flags[3]
            torch_object.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prior_flags[4]
        signal.alarm(0)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--run',action='store_true'); parser.add_argument('--plan',type=Path)
    parser.add_argument('--plan-sha'); parser.add_argument('--output',type=Path); args=parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_GPU_calls":0,"payload_bytes_read":0}')
    else: run(args.plan,args.plan_sha,args.output)
