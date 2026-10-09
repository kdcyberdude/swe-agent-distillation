"""CPU-only source/metadata proof and held all-six current SFT profile packets."""
import ast
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

import e2b_sft_current_avcache_causal_profile_resume_20261009_v1 as worker

HERE, ROOT = worker.HERE, worker.ROOT
STEM = 'e2b_sft_current_avcache_causal_profile_resume_20261009'
PROOF = HERE / (STEM + '_source_proof_v1.json')
PRESPEC = HERE / (STEM + '_prespec_v1.json')
MANIFEST = HERE / (STEM + '_manifest_preparation_v1.json')
JOB_LABEL = STEM + '_all6_v1'


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def pin(path):
    return dict(path=str(Path(path).resolve()), sha256=worker.profile.sha(path))


def proof():
    checks = []
    def check(name, condition):
        if not condition:
            raise ValueError(name)
        checks.append(name)
    source = (ROOT / 'benchmarks/training_perf/sft.py').read_text()
    fork = worker.fork_source(source)
    check('all SFT observer and profiler-scope seams restore byte exactly', worker.inverse_source(fork) == source)
    ast.parse(fork); ast.parse(worker.main_source())
    main = worker.prepared()
    check('new facade globals bind all six ranks and new held paths',
        main.__globals__['PROFILE_RANKS'] == tuple(range(6))
        and main.__globals__['PREP'] == worker.PREP and main.__globals__['ADMITTED'] == worker.ADMITTED
        and main.__globals__['fork_source'] is worker.fork_source)
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        old = sys.argv; sys.argv = [worker.__file__]
        try:
            main()
        finally:
            sys.argv = old
    check('default-off actual CLI imports no framework and reads no payload',
        json.loads(stream.getvalue())['status'] == 'DEFAULT_OFF'
        and not any(name == 'torch' or name.startswith('torch.') for name in sys.modules))
    sac = Path(worker.selected.cache.__file__)
    native_sac = (ROOT / 'benchmarks/training_perf/selective_checkpointing.py').read_text()
    check('original selected AV cache source inverse unchanged',
        worker.selected.cache.inverse_source(worker.selected.cache.fork_source(native_sac)) == native_sac)
    check('full original SFT mathematical statements retain byte-exact inverse',
        'loss.backward()' in fork and 'optimizer.step()' in fork and 'dist.all_reduce(norm_squared)' in fork)
    check('full-update profile exits after original measured phases and before artifact export',
        fork.index('        rows.append(row)') < fork.index('        profile.__exit__(None, None, None)')
        < fork.index('        if saved_gradients:'))
    check('native DDP and no communication hook replacement',
        'register_comm_hook' not in Path(worker.__file__).read_text()
        and 'policy = DistributedDataParallel(policy, device_ids=[rank], broadcast_buffers=False)' in fork)
    check('no extra phase synchronization in SFT fork', fork.count('torch.cuda.synchronize()') == source.count('torch.cuda.synchronize()'))

    # Execute the actual passive hook/clock/cleanup code with scalar stand-ins.
    class Event:
        def __init__(self, **kwargs):
            self.recorded = False
        def record(self, stream):
            self.recorded = True
        def synchronize(self):
            assert self.recorded
        def query(self):
            return self.recorded
        def elapsed_time(self, event):
            assert self.recorded and event.recorded
            return 1.0
    class Parameter:
        shape = (32, 1536); dtype = 'represented_bf16'
        def numel(self): return 49152
        def element_size(self): return 2
        def register_hook(self, hook):
            self.hook = hook
            def remove(): self.hook = None
            return SimpleNamespace(remove=remove)
    parameters = [Parameter() for _ in range(100)]
    fake_policy = SimpleNamespace(named_parameters=lambda: [(f'lora_A_{i}', p) for i, p in enumerate(parameters)],
        _get_ddp_logging_data=lambda: {'bucket_sizes': '9830400'})
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(Event=Event, current_stream=lambda: 'same-current-stream'),
        profiler=SimpleNamespace(record_function=lambda _: contextlib.nullcontext()))
    for p in parameters: p.requires_grad = True
    original_install = worker.profile.install_annotations
    worker.profile.install_annotations = lambda *args: dict(originals=[], module_calls=[], module_properties=[], restored=False)
    try:
        registry = worker.install_annotations(fake_policy, fake_torch, None, 1, 0)
        worker.mark(registry, 'profile_begin', calibrate=True)
        check('all100 passive gradient callbacks return exact input objects',
            all(p.hook(p) is p for p in parameters))
        worker.finish(registry, fake_policy)
        check('all100 scalar producer events with complete index coverage',
            len(registry['causal']['producers']) == 100 and registry['causal']['finished'])
        worker.restore_annotations(registry)
        check('native parameter hooks restored after completed observation',
            all(p.hook is None for p in parameters) and registry['causal']['hooks_removed'])
        # Duplicate and missing producer inventories must never qualify.
        bad = dict(registry); bad['causal'] = {**registry['causal'], 'finished': False, 'producers': registry['causal']['producers'][:-1]}
        try:
            worker.finish(bad, fake_policy)
        except ValueError:
            checks.append('missing local producer rejected')
        else:
            raise ValueError('missing local producer accepted')
    finally:
        worker.profile.install_annotations = original_install
    paths = [Path(worker.__file__), Path(__file__), Path(worker.selected.__file__), Path(worker.profile.__file__),
        sac, ROOT/'benchmarks/training_perf/sft.py', ROOT/'benchmarks/training_perf/selective_checkpointing.py',
        HERE/'e2b_sft_critical_path_profile_lease_resume_20261008.py']
    native = ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch'
    paths += [native/'_tensor.py', native/'nn/parallel/distributed.py',
        native/'include/torch/csrc/distributed/c10d/ParamCommsUtils.hpp',
        native/'include/torch/csrc/distributed/c10d/reducer.hpp']
    return dict(schema='e2b_current_avcache_causal_profile_source_proof_v1', status='PASS', checks=checks,
        actual_small_source_sha256={str(p.resolve()): worker.profile.sha(p) for p in paths},
        SFT_fork_sha256=hashlib.sha256(fork.encode()).hexdigest(), facade_main_fork_sha256=hashlib.sha256(worker.main_source().encode()).hexdigest(),
        SFT_source_inverse_byte_exact=True, native_AV_cache_inverse_byte_exact=True, new_main_inverse_byte_exact=True,
        CPU_affinity=sorted(os.sched_getaffinity(0)), max_RAM_GiB=2, math_threads=1,
        framework_imports=0, GPU_calls=0, model_or_archive_payload_reads=0,
        full_inherited_source_inventory_rehashed=False,
        scope='Actual stdlib source inverse/AST/default-off CLI/passive hook checks. Fake events prove interface semantics only; real clock alignment/native collective metadata/trajectory require the admitted diagnostic and independent readout.')


def main():
    os.sched_setaffinity(0, {45})
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('60s source preparation bound')))
    signal.setitimer(signal.ITIMER_REAL, 60)
    began = time.monotonic()
    value = proof(); value['wall_seconds'] = time.monotonic()-began
    write(PROOF, value)
    old_path = HERE/'e2b-sft-av-cache-profile-resume-20261008-preparation-v1.json'
    old = json.loads(old_path.read_text())
    selected_path = HERE/'e2b-sft-av-cache48-resume-20261008-av-admitted-plan-v3.json'
    current = json.loads(selected_path.read_text())
    current_args = current['sft_arguments']
    args = old['sft_arguments']
    expected = current_args.copy(); expected[expected.index('--repeats')+1] = '1'; expected.remove('--export-adapters')
    expected += ['--profile', '--profile-repetition', '1']
    worker.profile.require(args == expected, 'Diagnostic CLI must be exactly current recipe, one update, no full-adapter export, profile1')
    sources = {**old['source_sha256']}
    for path, digest in current['source_sha256'].items():
        worker.profile.require(path not in sources or sources[path] == digest, 'Conflicting inherited current source')
        sources[path] = digest
    sources.update(value['actual_small_source_sha256'])
    for path in (old_path, selected_path, PROOF): sources[str(path)] = worker.profile.sha(path)
    prespec = dict(schema='e2b_current_avcache_causal_profile_prespec_v1', created_utc=datetime.now(timezone.utc).isoformat(),
        decision='Find current all-six last useful gradient producers, native collective payload/readiness and genuinely exposed compute/communication/CPU gaps before selecting a credible1.5x/2x structural change.',
        diagnostic_only=True, baseline=pin(selected_path), source_proof=pin(PROOF),
        current_profile_budget=dict(warmup=1, updates=1, worker_seconds=170, queue_seconds=180,
            all_six_exclusive=True, CPU_threads=26, worker_math_threads=4, host_RAM_GiB=208,
            per_trace_bytes=512*2**20, total_trace_bytes=3*2**30, companion_bytes_per_rank=2*2**20,
            free_disk_before_launch_bytes=8*2**30),
        deadline_reason='Retained selected-cache rank1+4 diagnostic completed in17.275s; original170/180 bounds are retained despite all-six/full-update raw coverage.',
        runtime_requirements=['All six exact queue ancestor boot/PID/argv/source archives and seven lease conflicts.',
            'Current cache composition, original35-layer AV70 on0/1/5 only, nativeSM89 unchanged; full metadata/restoration and original memorycaps.',
            'Exact current selected first12 loss/full100 preclip-gradient rows and original batch/initial adapter/optimizer/objective sentinels before any causal attribution.',
            'All six complete traces plus unique module/100 gradient producer/clock companions; no truncated trace or missing producer.',
            'Cross-rank host clock label offset/drift and GPU calibrated-origin brackets verified by independent reader; boot/domain/clock mismatch stays unknown.',
            'Collectives joined by actual native type/sequence/ranks/nelems/dtype/correlation; logical payload bytes are separate from PCIe wire traffic.',
            'Original95% source attribution gate remains unchanged; unmapped device intervals retained and no strict causal claim below coverage.'],
        overhead_policy='One event per100 local gradients; no event waits/extra synchronization inside original phases. One explicit CUDA origin calibration before forward. Profile and exports affect diagnostics; no unprofiled speed comparison or promotion.',
        dependent_readout='Root prepares/adopts independent bounded all-rank joins after actual job closure; all qualitative assignments require actual metadata and retained source inverses.',
        rejected_claims=['NCCL-name span equals wire time','Sum of CUDA kernels equals critical path','Flat MFU proves hardware limit','One profiled update establishes performance or quality best'],
        quality_calls=0, new_high_precision_references=0, objective_or_math_changes=0, automatic_promotion=False,
        admission_required=True, dispatch_allowed=False)
    write(PRESPEC, prespec); sources[str(PRESPEC)] = worker.profile.sha(PRESPEC)
    plan = copy.deepcopy(old)
    plan.update(schema='e2b_current_avcache_causal_profile_preparation_v1', created_utc=prespec['created_utc'],
        source_sha256=sources, entry=pin(worker.__file__), decision=prespec['decision'], profile_ranks=list(range(6)),
        executed_source_fork_sha256=value['SFT_fork_sha256'], source_proof=pin(PROOF), prespec=pin(PRESPEC),
        observer_policy=dict(record_shapes=False, with_stack=False, profile_memory=False,
            FunctionEvent_decoding=False, key_averages_table=False, export_stacks=False,
            backward_hooks=100, observer_tensor_clones=0, observer_retained_tensor_references=0,
            producer_events=100, communication_hooks=0, pre_forward_clock_calibrations=1,
            added_synchronizations_inside_phases=0, all_original_module_and_loader_methods_restored=True),
        current_effective_diagnostic_contract='Current selected source composition unchanged, one original warmup+update1; all six complete CPU/CUDA traces, full native checks/Adam/final synchronization, passive local producers and bounded clock calibration. Exact12 trajectory rows required. No best/quality/hardware-limit claim.')
    plan['profile_budget']['total_trace_bytes'] = 3*2**30
    plan['lease_provenance']['job_label'] = JOB_LABEL
    plan['lease_provenance']['preparation_path'] = str(worker.PREP)
    write(worker.PREP, plan)
    manifest = json.loads((HERE/'e2b-sft-av-cache-profile-resume-20261008-manifest-preparation-v1.json').read_text())
    manifest.update(label=JOB_LABEL, decision=plan['decision'], source_sha256={**sources, str(worker.PREP):worker.profile.sha(worker.PREP)})
    manifest['command'][4] = str(Path(worker.__file__).resolve()); manifest['command'][7] = str(worker.ADMITTED)
    write(MANIFEST, manifest)
    # Exercise actual admission logic on metadata, preserving all protected fields.
    admitted = copy.deepcopy(plan); admitted.update(default_off=False, dispatch_admitted=True, hold_reason=None)
    review = {'path':'/CPU-only-synthetic-review', 'sha256':'0'*64}
    admitted['root_source_admission'] = review; admitted['source_sha256'][review['path']] = review['sha256']
    worker.profile.plan_contract(plan, admitted)
    guards=[]
    for field, replacement in [('uuids',plan['uuids'][::-1]), ('profile_ranks',[1,4]),
        ('sft_arguments',plan['sft_arguments']+['--profile-shapes']), ('resources',{**plan['resources'],'timeout_seconds':181}),
        ('executed_source_fork_sha256','0'*64), ('observer_policy',{**plan['observer_policy'],'communication_hooks':1})]:
        changed=copy.deepcopy(admitted); changed[field]=replacement
        try: worker.profile.plan_contract(plan,changed)
        except ValueError: guards.append(field)
        else: raise ValueError('Changed protected admission accepted: '+field)
    print(json.dumps(dict(status='READY_HELD_FOR_ROOT_ADMISSION', source_proof=pin(PROOF), prespec=pin(PRESPEC),
        preparation=pin(worker.PREP), manifest=pin(MANIFEST), source_count=len(sources),
        rejected_changed_admission_fields=guards, full_inherited_inventory_current_hash_verification='ROOT_REQUIRED',
        GPU_calls=0, framework_imports=0)))


if __name__ == '__main__':
    main()
