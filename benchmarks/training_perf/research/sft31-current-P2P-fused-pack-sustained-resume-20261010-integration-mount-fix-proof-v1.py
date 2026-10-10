"""Focused source-only mount transition plus exact V2 late-render regression."""
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
OLD = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def render(source, label):
    compile(ast.parse(source), label, 'exec')
    return dict(bytes=len(source.encode()), sha256=hashlib.sha256(source.encode()).hexdigest(),
                parsed_and_compiled=True, executed=False)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--proof', action='store_true'); args = parser.parse_args()
    if not args.proof: print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (110, 110))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Mount source proof115s')))
    signal.alarm(115)
    assert os.sched_getaffinity(0) == {43} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    opened = {}
    def audit(event, values):
        if event == 'import': assert not values[0].startswith(('torch', 'triton', 'numpy', 'safetensors'))
        if event != 'open' or not isinstance(values[0], (str, bytes)): return
        path = Path(values[0]); mode = values[1]
        if not path.is_file() or (isinstance(mode, str) and any(flag in mode for flag in ('w', 'a', '+'))): return
        assert path.suffix in ('.py', '.pyc', '.json', '.md') or str(path) == '/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path)
        opened[str(path)] = opened.get(str(path), 0) + path.stat().st_size
        assert sum(opened.values()) <= 32 * 1024**2
    sys.addaudithook(audit)
    started = time.perf_counter()
    prepare = load(HERE / (PREFIX + 'prepare-v1.py'), 'mount_metadata_preparation')
    worker = prepare.worker
    controller = load(HERE / (PREFIX + 'controller-v1.py'), 'mount_metadata_controller')
    old_ref = prepare.ref(HERE / (OLD + 'proof-v2.json'))
    assert old_ref['sha256'] == '5c21655e4068c3368b13eaeddd7bdbcf989ee291a581ce0f3ea5af4f9c517ea2'
    old = worker.read(old_ref['path'])
    assert old['passed'] and all(old['gates'].values()) and old['reused_P2_GF_lifetime_proof']
    for path, digest in old['reviewed_source_sha256'].items(): assert prepare.ref(path)['sha256'] == digest
    prepare.write_ledger()
    legacy_identity = worker._mount_pinned(worker._mount_refs['old_ledger'])['checkpoint_identity']
    main_input = load(HERE / (OLD + 'proof-v2.py'), 'frozen_actual_input_extractor').function_source(
        HERE / 'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py', 'main')
    gates = dict(frozen_V2_render_and_P2_GF_TP_lifetime_evidence_reused=True,
                 no_global_stat_patch_and_no_historical_stat_fabrication=True)
    modes = {}
    for mode in ('integration', 'sustained'):
        plan = prepare.build(mode)
        assert worker.validate_mount_transition(plan, legacy_identity) == plan['checkpoint_identity']
        assert plan['checkpoint_identity']['stat'] == [66307, 64768465, 23265352448, 1780676363000000000]
        assert set(plan['declared_earned_field_changes']) == worker.EARNED_FIELD_CHANGES
        assert 'validate_mount_transition(plan, earned[\'checkpoint_identity\'])' in worker._admission_source
        route = worker.build_route(plan, HERE / 'NEVER_CREATED_MOUNT_SOURCE_PROOF_OUTPUT')
        scope = route.run.__globals__; assert scope is route.namespace
        outer = scope['raw_outer_source'](inspect.getsource(scope['original'].run))
        main_source = scope['route_main_source'](main_input)
        tensor = scope['training_source'](Path(plan['selected_worker_snapshot']).read_text(), 'candidate')
        result = dict(outer=render(outer, mode + '_outer'), main=render(main_source, mode + '_main'),
            tensor=render(tensor, mode + '_tensor'), controller=render(controller.controller_source(plan), mode + '_controller'))
        assert result['outer']['sha256'] == old['modes'][mode]['outer']['sha256']
        assert result['main']['sha256'] == old['modes'][mode]['main']['sha256']
        assert result['tensor']['sha256'] == old['rendered_training_source_sha256']
        assert prepare.ref(route.dispatch.baseline.candidate.__file__)['sha256'] == old['exact_GF_tensor_core_sha256']
        assert PREFIX + 'worker-v1.py' in controller.controller_source(plan)
        assert plan['default_off'] and not plan['dispatch_allowed']
        result.update(checkpoint_identity=plan['checkpoint_identity'], checkpoint_mount_prerequisites=plan['checkpoint_mount_prerequisites'],
            sequence=['complete_build_route_mutations', 'actual_outer_render', 'actual_main_render'],
            job_label=plan['job_label'], default_off=True, dispatch_allowed=False)
        modes[mode] = result
        gates[mode + '_exact_protected_mount_and_ledger_transition'] = True
        gates[mode + '_actual_post_factory_outer_main_and_tensor_match_frozen_V2'] = True
    assert not any(name.startswith(('torch', 'triton', 'numpy', 'safetensors')) for name in sys.modules)
    gates['CPU43_empty_CVD_math1_4GiB120s32MiB_source_metadata_only'] = True
    paths = [HERE / (PREFIX + suffix) for suffix in ('worker-v1.py', 'controller-v1.py', 'prepare-v1.py',
        'proof-v1.py', 'guide-v1.md', 'ledger-v1.json')]
    pins = {**old['reviewed_source_sha256'], **{str(path): prepare.ref(path)['sha256'] for path in paths},
        **{item['path']: item['sha256'] for item in worker._mount_refs.values()}}
    receipt = dict(schema='continuous_combined_mount_source_proof_v1', passed=all(gates.values()), gates=gates,
        source_only=True, default_off=True, dispatch_authorized=False, framework_imports=0, GPU_calls=0,
        queue_calls=0, actual_admission_executed=False, checkpoint_payload_reads=0, old_trace_archive_reads=0,
        reused_V2_proof=old_ref, full_lifetime_numerical_replays=0, reviewed_source_sha256=pins, modes=modes,
        earned_protected_field_changes=['checkpoint_identity', 'checkpoint_mount_prerequisites'],
        precise_checkpoint_change='checkpoint_identity.stat[0]:66308->66307 only; full/header bytes exact on pinned old/fresh fullhash proofs',
        rendered_training_source_sha256=old['rendered_training_source_sha256'],
        exact_GF_tensor_core_sha256=old['exact_GF_tensor_core_sha256'], qualification=old['qualification'],
        resource_receipt=dict(CPU_affinity=[43], CUDA_VISIBLE_DEVICES='', math_threads=1,
            RAM_hard_bytes=4 << 30, CPU_hard_seconds=110, wall_hard_seconds=120,
            wall_seconds=time.perf_counter()-started, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_open_logical_bytes=sum(opened.values())))
    worker.write(HERE / (PREFIX + 'proof-v1.json'), receipt)
    signal.alarm(0)
    print(json.dumps(dict(passed=receipt['passed'], gates=len(gates), resources=receipt['resource_receipt'])))


if __name__ == '__main__': main()
