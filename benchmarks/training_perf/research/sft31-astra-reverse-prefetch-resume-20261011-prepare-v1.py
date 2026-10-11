"""Bounded CPU-only actual factory/controller composition and frozen PREP."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P = 'sft31-astra-reverse-prefetch-resume-20261011-'
OLD = 'sft31-current-first-local-attention-reference-resume-20261011-'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    sys.dont_write_bytecode = True
    reads, opened = 0, {}
    began = time.monotonic()

    def audit(event, args):
        nonlocal reads
        if event == 'import' and args[0].split('.')[0] in ('torch', 'numpy', 'triton', 'safetensors', 'pynvml'):
            raise AssertionError('No framework/device import in preparation')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0]))
            mode = args[1]
            if isinstance(mode, str) and not any(c in mode for c in 'wax+') and path.is_file():
                assert path.suffix not in ('.safetensors', '.bin', '.pt', '.pth')
                size = path.stat().st_size
                assert size <= 16 * 2**20 and reads + size <= 64 * 2**20
                reads += size
                if path.suffix in ('.py', '.json') and str(path).startswith(str(ROOT)):
                    opened[str(path.resolve())] = size
    sys.addaudithook(audit)
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
    worker = load(HERE / (P + 'worker-v1.py'), 'actual_reverse_Adam1_worker')
    prior_path = HERE / (OLD + 'preparation-v1.json')
    prior = json.loads(prior_path.read_text())
    contract = dict(schema='sft31_reverse_prefetch_Adam1_contract_v1', productive_updates=1,
        backward_prefetch=True, phases=['forward', 'backward'],
        expected_counts=dict(raw_gathers=237, async_gathers=236, synchronous_gathers=1,
            outer_entries=240, private_VJPs=1400, first_backward_drains=2, layer_device_joins=478),
        raw_cap_bytes_per_rank=3346366464, tensor_clone_bytes=0, tensor_export_bytes=0,
        native_warmup_reset=True, native_Adam=True, compact_terminal_only=True,
        timing_scope='original common-clock warm/reset-excluded Adam1 interval; terminal observer excluded',
        qualification=worker.QUALIFICATION)
    prep = dict(schema='sft31_reverse_prefetch_Adam1_preparation_v1', default_off=True,
        dispatch_allowed=False, cost=worker.COST, qualification=worker.QUALIFICATION,
        arms={'candidate': deepcopy(prior['arms']['candidate'])}, capture_contract=contract)
    prep['arms']['candidate']['job_label'] = 'sft31_astra_reverse_prefetch_Adam1_resume_20261011_v1'
    prep['arms']['candidate'].pop('capture_tensor_sha256', None)
    arm = prep['arms']['candidate']
    earned = json.loads(Path(arm['AP']['path']).read_text())
    plan = {**earned, 'budget': worker.bounded_budget(earned['budget']),
            'numerical_capture': {'contract': contract}}
    assert all(plan['budget'][key] < earned['budget'][key] for key in
               ('queue_seconds', 'controller_seconds', 'child_seconds', 'rank_seconds', 'worker_seconds'))
    base = worker.provider(prep, 'candidate')
    os.environ['LOCAL_RANK'] = '0'
    route = worker.build_route('candidate', plan, earned, base,
        HERE / (P + 'source-only-never-created-output'), prep)
    assert 'torch' not in sys.modules and not (HERE / (P + 'source-only-never-created-output')).exists()
    assert any(cls.__name__ == 'ReverseLayerProtocol' for cls in route.cache_protocol.__mro__)
    assert route.namespace['queued_leases'].__globals__ is route.namespace
    assert route.namespace['AP'] == worker.APS['candidate'] and route.namespace['__file__'] == str(worker.ENTRY)
    rendered = route.binding.continuous_owner.owner_class.__code__.co_filename
    assert 'private_combined_continuous' in rendered
    owner_source = ''.join(__import__('linecache').getlines(rendered))
    assert 'if self.phase != "forward" or self.visit_index == 60:' not in owner_source
    assert '"forward_only": False, "backward_prefetch": True' in owner_source
    assert '119 + 118 * _sustained_runtime.completed_updates' in owner_source
    raw = Path(earned['selected_worker_snapshot']).read_text()
    tensor = route.namespace['training_source'](raw, 'candidate')
    inverse = tensor.replace(worker.EXPORT_AFTER, worker.EXPORT_BEFORE, 1)
    assert hashlib.sha256(inverse.encode()).hexdigest() == arm['tensor_sha256']
    assert '_numerical_capture.phase' not in tensor and tensor.count('_numerical_capture.export') == 1
    assert 'optimizer.step()' in tensor
    assert tensor.rfind('optimizer.zero_grad') < tensor.rfind('optimizer.step()')
    for name, target, source in (
        ('raw_outer_source', 'globals_', inspect.getsource(route.route.worker.original.run)),
        ('route_main_source', 'namespace', inspect.getsource(route.route.worker.original.load_prior().main))):
        body = route.namespace[name](source)
        assert target + '.update(_numerical_capture=_numerical_capture)' in body
        if name == 'route_main_source':
            assert 'signal.alarm(150)' in body and 'signal.alarm(240)' not in body
    controller = load(HERE / (P + 'controller-v1.py'), 'actual_reverse_Adam1_controller')
    native_controller = load(Path(arm['controller']['path']), 'actual_original_N1_provider')
    _, composed = controller.compose('candidate', plan, earned, native_controller, worker)
    assert "['productive_updates']==1" in composed['verify_cache']
    assert "record['forward_only'] is False" in composed['verifier']
    assert "protocol['reverse_first_backward_returned'] == 2" in composed['verifier']
    assert "2 * (n + 1)" in composed['verifier']
    assert 'output.mkdir(exist_ok=False)' in composed['controller'] and 'active.mkdir()' in composed['controller']
    assert 'rank{i}.reverse.json' in composed['controller']
    assert worker.bounded_budget(earned['budget'])['queue_seconds'] == 180
    assert worker.reverse_counts(base.counts(1))['async_gathers'] == 236
    rejected = []
    for name, modify in (
        ('backward_not_opted_in', lambda c: c.update(backward_prefetch=False)),
        ('wrong_productive_updates', lambda c: c.update(productive_updates=6)),
        ('wrong_reverse_async_count', lambda c: c['expected_counts'].update(async_gathers=118)),
        ('expanded_raw_cap', lambda c: c.update(raw_cap_bytes_per_rank=3346366465)),
    ):
        malformed = deepcopy(plan)
        modify(malformed['numerical_capture']['contract'])
        try:
            worker.require_reverse(malformed)
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError(name)
    assert not any(name in sys.modules for name in ('torch', 'numpy', 'triton', 'safetensors', 'pynvml'))
    own = [HERE / (P + suffix) for suffix in (
        'candidate-v1.py', 'candidate-v2.py', 'worker-v1.py', 'controller-v1.py', 'observer-v1.py',
        'prepare-v1.py', 'integration-guide-v1.md', 'check-v1.py', 'check-v1.json')]
    # Preserve the original complete provider registry; add only explicit own files
    # and every repository source actually opened during this composition.
    additional = {str(path): digest(path) for path in own}
    additional[str(prior_path)] = digest(prior_path)
    for path in list(opened):
        if path not in prior['source_sha256'] and path not in additional:
            additional[path] = digest(path)
    prep['owned_source_sha256'] = {**prior['owned_source_sha256'], **additional}
    prep['source_sha256'] = {**prior['source_sha256'], **additional}
    proof = dict(passed=True, CPU=45, RAM_limit_bytes=1024**3, source_metadata_bytes=reads,
        seconds=time.monotonic() - began, framework_imports=0, GPU_calls=0, payload_reads=0,
        actual_current_factory_composed=True, reverse_builder_before_cache_composition=True,
        continuous_owner_loader_bound=True, native_tensor_body_export_only_inverse=True,
        native_N1_selected_cache_verifier=True, reverse_runtime_reader_composed=True,
        productive_updates_contract_explicit=True, output_directories_created=True,
        actual_rank_alarm_150_seconds=True, rejected_reverse_contracts=rejected,
        NUMEXPR_before_imports_and_queue_environment=True, default_off=True,
        captures_no_operands=True, authority_or_queue_action=False,
        capture_tensor_sha256=hashlib.sha256(tensor.encode()).hexdigest(),
        rendered_owner_sha256=hashlib.sha256(owner_source.encode()).hexdigest(),
        verifier_sha256=hashlib.sha256(composed['verifier'].encode()).hexdigest(),
        qualification=worker.QUALIFICATION,
        limitations=['CPU source composition only', 'fresh independent source review/root authority required',
                    'CUDA/NCCL scheduling, fit and finite state untested', 'absolute numerical reference and quality held'])
    prep['source_preparation'] = proof
    prep['fresh_root_review_cost_authority_required'] = True
    target = HERE / (P + 'preparation-v1.json')
    target.write_text(json.dumps(prep, indent=2) + '\n')
    manifest = dict(label=arm['job_label'], kind='diagnostic', gpus=list(range(6)),
        cpu_threads=24, worker_threads=4, max_ram_gib=180, timeout_seconds=180,
        decision='One original warm/reset/Adam1 reverse raw-prefetch route/cleanup/finite screen; no quality or performance promotion.',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(HERE / (P + 'controller-v1.py')),
                 '--run', '--plan', str(worker.APS['candidate']), '--output', '{output}'],
        environment={'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'NUMEXPR_MAX_THREADS': '4', 'NUMEXPR_NUM_THREADS': '4'},
        source_sha256={**prep['source_sha256'], str(target): digest(target)},
        max_gpu_memory_mib=earned['budget']['GPU_memory_MiB'])
    (HERE / (P + 'queue-manifest-PREP-v1.json')).write_text(json.dumps(manifest, indent=2) + '\n')
    (HERE / (P + 'source-check-v1.json')).write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
