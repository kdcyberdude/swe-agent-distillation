"""Focused stdlib late-render regression; retain prior lifetime evidence."""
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
import traceback

HERE = Path(__file__).resolve().parent
V1 = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-'
PREFIX = V1 + 'render-fix-'
TENSOR_SHA = 'c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
GF_SHA = '2812a8e5cba38798340a271f59c6a35d1850974815fb970515067ac6c1a5060c'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def rendered(source, label):
    compile(ast.parse(source), label, 'exec')
    return dict(bytes=len(source.encode()), sha256=hashlib.sha256(source.encode()).hexdigest(),
                parsed_and_compiled=True, executed=False)


def function_source(path, name):
    source = Path(path).read_text()
    matches = [node for node in ast.parse(source).body
               if isinstance(node, ast.FunctionDef) and node.name == name]
    assert len(matches) == 1
    node = matches[0]
    return ''.join(source.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--proof', action='store_true'); args = parser.parse_args()
    if not args.proof: print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (110, 110))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Bounded source regression')))
    signal.alarm(115)
    assert os.sched_getaffinity(0) == {43} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    opened = {}
    def audit(event, values):
        if event == 'import':
            assert not values[0].startswith(('torch', 'triton', 'numpy')), 'No framework imports'
        if event != 'open' or not isinstance(values[0], (str, bytes)): return
        path = Path(values[0]); mode = values[1]
        if not path.is_file() or (isinstance(mode, str) and any(flag in mode for flag in ('w', 'a', '+'))): return
        assert path.suffix in ('.py', '.pyc', '.json', '.md'), 'Source/metadata only: ' + str(path)
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path), 'No job reads'
        opened[str(path)] = opened.get(str(path), 0) + path.stat().st_size
        assert sum(opened.values()) <= 20 * 1024**2, 'Bounded source/metadata reads'
    sys.addaudithook(audit)
    started = time.perf_counter()
    reused_path = HERE / (V1 + 'proof-v1.json')
    reused_ref = ref(reused_path)
    assert reused_ref['sha256'] == 'd8adb45c5ec2154facb2af0075e65289175b37258f08f53968da7e10a17514dc'
    reused = json.loads(reused_path.read_text())
    assert reused['passed'] and all(reused['gates'].values()) and reused['P2']['passed'] and reused['GF']['passed']
    for path, digest in reused['reviewed_source_sha256'].items(): assert ref(path)['sha256'] == digest
    audit_ref = ref(HERE / (V1 + 'late-render-failure-audit-v1.json'))
    assert audit_ref['sha256'] == 'b5e56a2ed355b96261d1d26b0d0ea0c54ed1c15b3dd72f7f1f7179bb54639128'
    old = load(HERE / (V1 + 'worker-v1.py'), 'reproduce_frozen_V1_late_main')
    plan = old.read(old.PREPS['integration'])
    old_route = old.build_route(plan, HERE / 'NEVER_CREATED_RENDER_REGRESSION_OUTPUT')
    outer_path = HERE / 'sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py'
    main_path = HERE / 'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py'
    outer_input = inspect.getsource(old_route.namespace['original'].run)
    assert outer_input == function_source(outer_path, 'run')
    main_input = function_source(main_path, 'main')
    assert rendered(outer_input, 'exact_outer')['sha256'] == '29130310b89ff6aedc1f3b0f741506ee07380534bfe2cbfac7caf981bbcf7a35'
    assert rendered(main_input, 'exact_main')['sha256'] == '8992b2bc90199bd5b061a6cc92ae5c305de22efb66782f13fea5fee614b2c78b'
    old_outer = rendered(old_route.run.__globals__['raw_outer_source'](outer_input), 'V1_actual_outer')
    try:
        old_route.run.__globals__['route_main_source'](main_input)
    except RecursionError as error:
        frames = traceback.extract_tb(error.__traceback__)
        failure = dict(type=type(error).__name__, message=str(error), frame_count=len(frames),
            main_source_frames=sum(frame.name == 'main_source' for frame in frames),
            centered_route_main_source_frames=sum(frame.name == 'route_main_source' for frame in frames))
        assert failure['main_source_frames'] > 1 and failure['centered_route_main_source_frames'] > 1
    else: raise AssertionError('Frozen V1 actual main must reproduce RecursionError')
    worker = load(HERE / (PREFIX + 'worker-v2.py'), 'focused_repaired_worker')
    prepare = load(HERE / (PREFIX + 'prepare-v2.py'), 'focused_repaired_prepare')
    controller = load(HERE / (PREFIX + 'controller-v2.py'), 'focused_repaired_controller')
    gates = dict(frozen_V1_actual_late_main_recursion_reproduced=True,
        prior_P2_GF_controller_TP_lifetime_evidence_reused_without_replay=True)
    modes = {}
    for mode in ('integration', 'sustained'):
        current = prepare.build(mode)
        route = worker.build_route(current, HERE / 'NEVER_CREATED_RENDER_REGRESSION_OUTPUT')
        scope = route.run.__globals__
        assert scope is route.namespace
        assert scope['raw_outer_source'] is route.outer_source and scope['route_main_source'] is route.main_source
        # This is the actual nested initializer order, after every factory mutation.
        outer = scope['raw_outer_source'](inspect.getsource(scope['original'].run))
        assert 'source=route_main_source(inspect.getsource(prior.main))' in outer
        main_render = scope['route_main_source'](main_input)
        assert 'namespace.update(_sustained_runtime=_sustained_runtime' in main_render
        assert "globals_.update(_sustained_runtime=_sustained_runtime" in outer
        tensor = scope['training_source'](Path(current['selected_worker_snapshot']).read_text(), 'candidate')
        assert hashlib.sha256(tensor.encode()).hexdigest() == TENSOR_SHA
        core_ref = ref(route.dispatch.baseline.candidate.__file__)
        assert core_ref['sha256'] == GF_SHA and Path(core_ref['path']) == HERE / (worker.GF + 'candidate-v1.py')
        controller_render = controller.controller_source(current)
        assert PREFIX + 'worker-v2.py' in controller_render
        assert current['default_off'] and not current['dispatch_allowed']
        assert current['endpoint_updates'] == {'candidate': 512}
        assert worker.PREPS[mode].name == PREFIX + f'prepare-{mode}-v2.json'
        assert worker.APS[mode].name == PREFIX + f'admitted-{mode}-v2.json'
        modes[mode] = dict(sequence=['complete_build_route_mutations', 'actual_outer_render', 'actual_main_render'],
            outer=rendered(outer, mode + '_actual_outer'), main=rendered(main_render, mode + '_actual_main'),
            tensor=rendered(tensor, mode + '_unchanged_tensor'),
            controller=rendered(controller_render, mode + '_controller'), exact_GF_tensor_core=core_ref,
            default_off=True, dispatch_allowed=False)
        gates[mode + '_actual_post_factory_outer_then_main_parses_and_compiles'] = True
        gates[mode + '_tensor_and_GF_core_exact_and_default_off'] = True
    assert not any(name.startswith(('torch', 'triton', 'numpy')) for name in sys.modules)
    gates['CPU43_empty_CVD_math1_4GiB_bounded_source_only'] = True
    paths = [Path(__file__), worker.ENTRY, HERE / (PREFIX + 'controller-v2.py'),
        HERE / (PREFIX + 'prepare-v2.py'), HERE / (PREFIX + 'guide-v2.md'), outer_path, main_path]
    pins = {**reused['reviewed_source_sha256'], **{str(path): ref(path)['sha256'] for path in paths}}
    receipt = dict(schema='continuous_combined_late_render_regression_v2', passed=all(gates.values()),
        gates=gates, source_only=True, default_off=True, dispatch_authorized=False,
        framework_imports=0, GPU_calls=0, actual_admission_executed=False, queue_calls=0,
        actual_job_reads=0, tensor_payload_reads=0, source_archives_read=0, raw_corpus_reads=0,
        reused_proof=reused_ref, reused_failure_audit=audit_ref,
        reused_P2_GF_lifetime_proof=True, full_lifetime_replays=0,
        rendered_training_source_sha256=TENSOR_SHA, exact_GF_tensor_core_sha256=GF_SHA,
        input_providers=dict(outer=ref(outer_path), main=ref(main_path)),
        V1_actual_outer=old_outer, V1_actual_main_error=failure, modes=modes,
        reviewed_source_sha256=pins, qualification=reused['qualification'],
        limitations=['Source render/compile only; generated tensor/main/outer/controller sources were not executed.',
            'Fresh root admission and actual Adam6 runtime/fit/finite gate remain required before sustained dispatch.'],
        resource_receipt=dict(CPU_affinity=[43], CUDA_VISIBLE_DEVICES='', math_threads=1,
            RAM_hard_bytes=4 * 1024**3, CPU_hard_seconds=110, wall_hard_seconds=120,
            wall_seconds=time.perf_counter() - started, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_open_logical_bytes=sum(opened.values())))
    worker.write(HERE / (PREFIX + 'proof-v2.json'), receipt)
    signal.alarm(0)
    print(json.dumps(dict(passed=receipt['passed'], gates=len(gates),
        wall_seconds=receipt['resource_receipt']['wall_seconds'], frozen_training_sha256=TENSOR_SHA)))


if __name__ == '__main__': main()
