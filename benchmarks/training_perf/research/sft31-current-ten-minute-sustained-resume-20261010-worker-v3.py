"""Default-off executable continuous learner; private current-MLP source only."""
import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import linecache
import math
import os
from pathlib import Path
import sys
import threading
import time
from types import FunctionType, SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-ten-minute-sustained-resume-20261010-'
ENTRY = Path(__file__).resolve()
PREPS = {mode: HERE / (PREFIX + f'preparation-{mode}-v3.json') for mode in ('integration', 'sustained')}
APS = {mode: HERE / (PREFIX + f'admitted-plan-{mode}-v3.json') for mode in PREPS}
PREP = AP = None
MLP_ENTRY = HERE / 'sft31-current-sharded-MLP-replay-resume-20261010-entry-v1.py'
MLP_INSTALLER = MLP_ENTRY.with_name('sft31-current-sharded-MLP-replay-resume-20261010-installer-v1.py')
BINDING1 = HERE / 'sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v1.py'
BINDING2 = BINDING1.with_name(BINDING1.name.replace('-v1.py', '-v2.py'))
DISPATCH = HERE / 'sft31-current-GPU-resident-backward-resume-20261010-installer-v1.py'
STRICT = HERE / 'sft31-current-raw-q59-localization-resume-20261010-strict-backward-helper-v1.py'
GPU_ENTRY = HERE / 'sft31-current-GPU-accum-full-update1-resume-20261010-entry-v1.py'
EARNED_FIELD_CHANGES = frozenset(('schema', 'prepared_utc', 'job_label', 'decision', 'hold_reason',
    'source_sha256', 'root_binding', 'held_commands', 'future_queue_schema', 'source_check',
    'source_preparation_verification', 'scope', 'budget', 'resource_proposal',
    'endpoint_updates', 'worker_arguments_by_arm', 'active_performance_target', 'status',
    'original_corpus', 'sustained_runtime', 'current_MLP_prerequisites',
    'declared_earned_field_changes', 'expected_dynamic_counts', 'qualification_policy'))
QUALITY_DECLARATION = 'New repeated-six-batch continuous learner cohort: short allbatch6 and600s usefulMFU require fresh runtime/count/fit/finite evidence. No numerical, pilot, broad quality, controlled speed, sustainedhardware or time-to-equivalent-quality inheritance.'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


sys.path.insert(0, str(HERE))
pristine = load(MLP_ENTRY, 'pristine_current_MLP_prerequisite')
seams = load(HERE / (PREFIX + 'installer-v1.py'), 'frozen_sustained_inverse_seams')
cohort_source = load(HERE / (PREFIX + 'candidate-v1.py'), 'frozen_sustained_accounting')
require, read, sha, write = pristine.require, pristine.read, pristine.sha, pristine.write


class PowerSampler:
    """Root host samples actual board power with read-time brackets; never tags coverage."""
    def __init__(self, uuids):
        import pynvml
        self.nv = pynvml; self.nv.nvmlInit()
        self.handles = {uuid: self.nv.nvmlDeviceGetHandleByUUID(uuid) for uuid in uuids}
        self.samples = {uuid: [] for uuid in uuids}; self.errors = []
        self.lock, self.done = threading.Lock(), threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True); self.thread.start()

    def poll(self):
        while not self.done.is_set():
            for uuid, handle in self.handles.items():
                before = time.perf_counter_ns()
                try:
                    watts = self.nv.nvmlDeviceGetPowerUsage(handle) / 1000
                    after = time.perf_counter_ns()
                    with self.lock:
                        require(sum(len(v) for v in self.samples.values()) < 24000, 'Bounded board sample retention')
                        self.samples[uuid].append(((before + after) // 2, watts, before, after))
                except Exception as error:
                    with self.lock:
                        if len(self.errors) < 8: self.errors.append(dict(uuid=uuid, type=type(error).__name__))
            self.done.wait(.5)

    def interval(self, start_ns, end_ns):
        # The sampler began before warmup; a post-end sample must bracket the interval.
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            with self.lock:
                if all(values and values[-1][0] >= end_ns for values in self.samples.values()): break
            time.sleep(.05)
        helper = load(HERE.parent / 'energy.py', 'private_exact_power_integration')
        with self.lock: samples = {k: list(v) for k, v in self.samples.items()}; errors = list(self.errors)
        seconds = (end_ns - start_ns) / 1e9
        per_gpu = {uuid: helper.integrate_samples([(v[0] / 1e9, v[1]) for v in values],
                   start_ns / 1e9, end_ns / 1e9, max_gap=2.) for uuid, values in samples.items()}
        total = sum(v['joules'] for v in per_gpu.values()) if all(v['joules'] is not None for v in per_gpu.values()) else None
        return dict(method='NVML sampled board power, actual per-read monotonic brackets',
            start_monotonic_ns=start_ns, end_monotonic_ns=end_ns, seconds=seconds,
            per_gpu=per_gpu, sample_counts={k: len(v) for k, v in samples.items()},
            first_last_read_brackets={k: ([list(v[0][2:]), list(v[-1][2:])] if v else None) for k, v in samples.items()},
            max_gap_seconds=2., joules=total, mean_gpu_board_watts=total / seconds if total is not None else None,
            errors=errors, scope='Six boards over the common full productive interval; actual coverage clipping, no extrapolation; CPU/RAM/PSU excluded')

    def close(self):
        self.done.set(); self.thread.join(timeout=2)
        require(not self.thread.is_alive(), 'Owned board sampler terminated')


class Runtime(cohort_source.SustainedCohort):
    def __init__(self, plan):
        self.plan = plan
        super().__init__(plan['original_corpus']['batches'], enabled=True)
        self.rank = self.torch = self.dist = self.device = self.power = None
        self.start_ns = self.end_ns = self.start_utc_ns = None
        self.control_broadcasts = 0

    def ready(self, uuids, rank):
        import torch
        import torch.distributed as dist
        require(self.rank is None and uuids == self.plan['GPU_UUIDs'], 'One admitted device-ready callback')
        self.rank, self.torch, self.dist, self.device = rank, torch, dist, torch.device('cuda', rank)
        if rank == 0: self.power = PowerSampler(uuids)

    def broadcast(self, values):
        value = self.torch.tensor(values if self.rank == 0 else [0] * len(values),
                                  dtype=self.torch.int64, device=self.device)
        self.dist.broadcast(value, src=0)
        self.control_broadcasts += 1
        return value.tolist()

    def begin(self, start, energy, uuids, rank):
        require(rank == self.rank and self.rank is not None, 'Actual ready rank before productive boundary')
        root_ns, utc_ns = self.broadcast([time.perf_counter_ns(), time.time_ns()])
        require(root_ns > 0 and utc_ns > 0, 'Actual int64 root clock boundary')
        self.start_ns, self.start_utc_ns = root_ns, utc_ns
        super().begin(dict(root_monotonic_ns=root_ns, root_utc_ns=utc_ns,
                           original_local_step_snapshot=start, control_broadcast_in_denominator=True))

    def complete(self, step, row):
        if step == 0:
            return super().complete(0, row, {}, {})
        require(self.started and not self.done and step == self.completed_updates + 1
                and row['optimizer_step'] == row['repetition'] == step
                and row['batch_index'] == (step - 1) % 6 and not row['profiled'],
                'One complete actual Adam update, original batch order, no profiler')
        batch = self.batches[row['batch_index']]
        require(row['batch_sha256'] == batch['sha256']
                and row['global_input_tokens'] == batch['global_input_tokens']
                and row['global_target_tokens'] == batch['global_target_tokens']
                and math.isfinite(row['useful_model_training_flops_estimate'])
                and row['useful_model_training_flops_estimate'] > 0, 'Original useful work and supervised objective')
        elapsed_ns = time.perf_counter_ns() - self.start_ns
        limit = self.plan['sustained_runtime']
        stop = step >= 6 if limit['mode'] == 'integration' else elapsed_ns >= 600 * 10**9
        status = -1 if elapsed_ns > limit['productive_seconds_max'] * 10**9 else int(stop)
        actual_step, status, elapsed_ns = self.broadcast([step, status, elapsed_ns])
        require(actual_step == step and status in (0, 1) and elapsed_ns >= 0,
                'Root shared stop gate; productive cap failure cannot become success')
        expected_stop = step >= 6 if limit['mode'] == 'integration' else elapsed_ns >= 600 * 10**9
        require(status == int(expected_stop) and elapsed_ns <= limit['productive_seconds_max'] * 10**9,
                'All ranks validate the root nanosecond stop decision')
        seconds = elapsed_ns / 1e9
        require(not self.rows or seconds > self.rows[-1]['root_complete_seconds'], 'Actual monotonic completion clock')
        row['root_complete_seconds'] = seconds
        row['root_complete_nanoseconds'] = elapsed_ns
        require(len(json.dumps(row, allow_nan=False).encode()) <= 32768, 'Scalar32KiB/update retention')
        self.completed_updates = step; self.rows.append(dict(row))
        if status == 1:
            require((limit['mode'] == 'integration' and step == 6)
                    or (limit['mode'] == 'sustained' and seconds >= 600
                        and (len(self.rows) == 1 or self.rows[-2]['root_complete_seconds'] < 600)),
                    'First qualifying complete update or exact all-six-batch integration endpoint')
            self.done, self.end_ns = True, time.perf_counter_ns()
            self.end_boundary = dict(local_post_control_monotonic_ns=self.end_ns,
                local_post_control_utc_ns=time.time_ns(), seconds=(self.end_ns - self.start_ns) / 1e9)
            require(self.end_boundary['seconds'] <= limit['productive_seconds_max'], 'All final control overhead fits productive cap')

    def report(self):
        require(self.done and self.control_broadcasts == self.completed_updates + 1, 'N stop broadcasts plus one counted start broadcast')
        return dict(updates=self.completed_updates, start=self.start_boundary, end=self.end_boundary,
            controls=self.control_broadcasts, counts=cohort_source.expected_counts(self.completed_updates),
            scope='Actual root start / per-rank post-final-control clock; publication/export excluded',
            quality_qualified=False, sustained_MFU_qualified=False)

    def account(self, gathered, result, nominal_flops):
        require(self.rank == 0 and len(gathered) == 6 and nominal_flops == 1124100000000000,
                'Actual six-rank result and unchanged dense BF16/FP32-accum peak1124.1TF/s')
        reports = [r['sustained'] for r in gathered]
        require(all(r['updates'] == self.completed_updates and r['start']['root_monotonic_ns'] == self.start_ns
                    and r['controls'] == self.completed_updates + 1 for r in reports), 'Common clock and actual N all six ranks')
        end_ns = max(r['end']['local_post_control_monotonic_ns'] for r in reports)
        seconds = (end_ns - self.start_ns) / 1e9
        require(seconds <= self.plan['sustained_runtime']['productive_seconds_max'], 'Full all-rank control-completion cap')
        energy = self.power.interval(self.start_ns, end_ns)
        rows = [r['rows'][1:] for r in gathered]
        if self.plan['sustained_runtime']['mode'] == 'sustained':
            accounting = cohort_source.account(rows, seconds, nominal_flops, energy)
        else:
            require(all(len(r) == 6 for r in rows), 'All-batch integration6 actual rows')
            work = sum(row['useful_model_training_flops_estimate'] for rank in rows for row in rank)
            tokens = sum(row['global_input_tokens'] for row in rows[0])
            accounting = dict(updates=6, seconds=seconds, useful_flops=work, input_tokens=tokens,
                target_tokens=sum(row['global_target_tokens'] for row in rows[0]),
                MFU_percent=100 * work / seconds / nominal_flops, board_energy=energy,
                scope='Short all-original-batch integration diagnostic; not ten-minute qualification')
        result['legacy_step_boundary_measured_loop'] = result['measured_loop']
        result['sustained_accounting'] = accounting
        result['measured_loop'] = dict(updates=self.completed_updates, seconds=seconds,
            input_tokens=accounting['input_tokens'], target_tokens=accounting['target_tokens'],
            input_tokens_per_second=accounting['input_tokens'] / seconds,
            useful_model_training_flops_estimate_total=accounting['useful_flops'],
            estimated_mfu_pct_of_nominal_dense_bf16=accounting['MFU_percent'],
            joules=energy['joules'], board_energy=energy,
            scope='Common actual root start through latest all-rank post-stop-control boundary; all inter-update checks/stalls/control included')
        result.update(DRAM_bandwidth=None, PCIe_bandwidth=None, P2P_bandwidth=None,
            sustained_quality_qualified=False, sustained_MFU_qualified=False,
            sustained_cohort='Original six frozen batches cycled, current arithmetic, new repeated-epoch cohort')


def compile_module(source, path, name, namespace=None):
    scope = {'__file__': str(path), '__name__': name, **(namespace or {})}
    filename = str(path) + ':private_sustained'
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    exec(compile(source, filename, 'exec'), scope)
    return NS(**scope)


def compile_functions(source, names, namespace):
    selected = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in names]
    require({n.name for n in selected} == set(names), 'Actual factory/helper definitions')
    filename = str(ENTRY) + ':actual_sustained_callbacks:' + ','.join(names)
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    exec(compile(ast.Module(body=selected, type_ignores=[]), filename, 'exec'), namespace)


def training_source(source, mode):
    current = pristine.training_source(source, mode)
    require(hashlib.sha256(current.encode()).hexdigest() == '7202210bceea98bd0ef3c137ce4f948e2dedb8e014f40ef06037f7048b056a7b',
            'Actual current sharded/MLP rendered tensor source')
    changed = seams.loop_source(current)
    additions = (
        ('    gathered = [None] * world', "    report['sustained'] = _sustained_runtime.report()\n    gathered = [None] * world"),
        ('        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\\n")',
         '        _sustained_runtime.account(gathered, result, nominal_flops)\n        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\\n")'),
        ('\n    _layer_shard_storage_guard(args.activation_storage)\n',
         '\n    _layer_shard_storage_guard(args.activation_storage)\n    if args.profile or args.capture_attention or args.quality_inputs:\n        raise ValueError("Sustained measurement rejects profiling/capture/heldout evaluation")\n'),
    )
    return seams.change(changed, additions)


def build_route(plan, output):
    """All altered objects belong to newly loaded private modules, never frozen globals."""
    route = load(MLP_ENTRY, 'new_private_current_MLP_route')
    v4, gpu = route.worker, route.worker.base
    runtime = Runtime(plan)
    old_loader = route.load
    dispatch = compile_module(seams.dispatch_source(DISPATCH.read_text()), DISPATCH,
        'new_sustained_dispatch', {'_sustained_runtime': runtime, '_sustained_expected_counts': cohort_source.expected_counts})
    strict = compile_module(seams.strict_source(STRICT.read_text()), STRICT,
        'new_sustained_strict', {'_sustained_runtime': runtime})
    binding1 = compile_module(seams.binding_source(BINDING1.read_text()), BINDING1,
        'new_sustained_raw_binding', {'_sustained_runtime': runtime})
    binding2 = load(BINDING2, 'frozen_secondary_cleanup_correction')
    corrected = binding2.corrected_source(inspect.getsource(binding1.make_scope_module))
    bind_namespace = {**vars(binding1), '_retain_layer_shard_secondaries': binding2.retain_secondaries}
    compile_functions(corrected, ('make_scope_module',), bind_namespace)
    binding = NS(**bind_namespace)
    mlp_source = MLP_INSTALLER.read_text()
    count_before = '            write(output / f"inner-MLP-checkpoint-bypass-rank{rank}.json",'
    count_after = '            stats.update(expected_total_private_VJP_calls=700 * (_sustained_runtime.completed_updates + 1),\n                         expected_outer_layer_entries=120 * (_sustained_runtime.completed_updates + 1))\n' + count_before
    mlp = compile_module(seams.change(mlp_source, ((count_before, count_after),)), MLP_INSTALLER,
        'new_sustained_MLP_restore', {'_sustained_runtime': runtime})

    def private_load(path, name):
        for expected, value in ((DISPATCH, dispatch), (STRICT, strict), (BINDING2, binding), (MLP_INSTALLER, mlp)):
            if Path(path) == expected: return value
        return old_loader(path, name)
    dispatch.load = private_load
    # Functions created by exec must use their original dictionaries, not copied NS vars.
    dispatch.install.__globals__['load'] = private_load
    gpu.load = private_load; v4.load = private_load; route.load = private_load
    gpu._sustained_runtime = runtime
    gpu_context_source = seams.entry_source(GPU_ENTRY.read_text()).replace(
        'Observer-free raw replica32 GPU-accum update1 diagnostic; original final CPU casts; absolute accuracy, pilot and speed qualification held',
        'Continuous current MLP/P2P GPU-activation/GPU-return cohort; actual N genuine Adam updates; all numerical, quality and sustained promotion held')
    compile_functions(gpu_context_source,
        ('raw_route_context', 'strict_training_step'), vars(gpu))
    v4.strict_training_step = route.strict_training_step = gpu.strict_training_step
    original_ready = route.raw_training_ready
    def ready(policy):
        original_ready(policy)
        runtime.ready(plan['GPU_UUIDs'], int(os.environ['LOCAL_RANK']))
    route.raw_training_ready = ready
    route.training_source = training_source
    original_storage = v4.layer_shard_storage_guard
    storage_ns = dict(original_storage.__globals__)
    storage_source = inspect.getsource(original_storage).replace("{'candidate': 1}", "{'candidate': 512}")
    # The original source uses a double-quoted literal.
    storage_source = storage_source.replace('{"candidate": 1}', '{"candidate": 512}')
    require(storage_source != inspect.getsource(original_storage), 'Exact private512 startup endpoint guard')
    compile_functions(storage_source, ('layer_shard_storage_guard',), storage_ns)
    v4.layer_shard_storage_guard = route.layer_shard_storage_guard = storage_ns['layer_shard_storage_guard']
    original_outer, original_main = route.raw_outer_source, route.route_main_source
    def inject(source, marker, target):
        extra = marker + '\n    ' + target + '.update(_sustained_runtime=_sustained_runtime,_sustained_begin=_sustained_begin,_sustained_complete=_sustained_complete)'
        return seams.change(source, ((marker, extra),))
    def outer_source(source):
        changed = original_outer(source)
        changed = inject(changed, "    globals_['_layer_shard_storage_guard']=_layer_shard_storage_guard", 'globals_')
        return seams.change(changed, (("'ENDPOINTS':{'candidate':1}", "'ENDPOINTS':{'candidate':512}"),))
    def main_source(source):
        changed = original_main(source)
        changed = inject(changed, "    namespace['_layer_shard_storage_guard']=_layer_shard_storage_guard", 'namespace')
        changes = [('Declared240s held GPU-accum update1 rank', 'Declared admitted sustained cohort rank')]
        changes.append(('dict(mode=args.mode,endpoint_updates=n,',
                        'dict(mode=args.mode,endpoint_updates=_sustained_runtime.completed_updates,maximum_endpoint_updates=n,'))
        if plan['budget']['rank_seconds'] != 240:
            changes.append(('signal.alarm(240)', f"signal.alarm({plan['budget']['rank_seconds']})"))
        return seams.change(changed, tuple(changes))
    route.raw_outer_source, route.route_main_source = outer_source, main_source
    namespace = {**vars(route.worker.original), **vars(route), '__file__': str(ENTRY), 'AP': AP, 'PREP': PREP,
        'admission': admission, '_sustained_runtime': runtime,
        '_sustained_begin': runtime.begin, '_sustained_complete': runtime.complete}
    leases = FunctionType(route.queued_leases.__code__, namespace, 'queued_leases')
    namespace['queued_leases'] = leases
    run = FunctionType(route.run.__code__, namespace, 'run')
    return NS(runtime=runtime, run=run, namespace=namespace, route=route, binding=binding,
              dispatch=dispatch, strict=strict, mlp=mlp, outer_source=outer_source, main_source=main_source)


def admission(path):
    global AP, PREP
    path = Path(path).resolve()
    mode = next((key for key, value in APS.items() if value == path), None)
    require(mode is not None, 'Exact new integration/sustained AP')
    AP, PREP = path, PREPS[mode]
    prep, plan = read(PREP), read(AP)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and set(plan) == set(prep) | {'root_source_admission'}, 'Root-only default-off admission')
    mutable = {'default_off', 'dispatch_allowed', 'source_sha256', 'hold_reason', 'layer_sharded_binding', 'inner_mlp_replay'}
    require(all(plan[key] == value for key, value in prep.items() if key not in mutable), 'Exact new workload/interval/cost/qualification contract')
    for key in ('layer_sharded_binding', 'inner_mlp_replay'):
        require(plan[key] == {**prep[key], 'root_admitted': True, 'source_review_passed': True}, 'Only reviewed binding switches')
    review = plan['root_source_admission']
    pristine.worker.base.pinned_record(review, 'Actual independent sustained source review')
    require(review['source_review_passed'] is True and review['all_qualification_held'] is True,
            'Source review cannot promote sustained/numerical/quality result')
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP), review['path']: review['sha256']}, 'AP exact protected registry')
    for name, digest in plan['source_sha256'].items(): require(sha(name) == digest, 'Pinned sustained source: ' + name)
    earned = pristine.admission(pristine.AP)  # REAL pristine admission; never called on a mutated API.
    require(set(plan['declared_earned_field_changes']) == EARNED_FIELD_CHANGES,
            'Exact declared source/cohort/clock/bounds differences only')
    changed = EARNED_FIELD_CHANGES | {'root_source_admission'}
    require(all(plan[key] == value for key, value in earned.items() if key not in changed), 'Pristine earned current MLP workload preserved')
    durations = dict(rank_seconds=240, child_seconds=270, controller_seconds=285, queue_seconds=300) if mode == 'integration' else dict(rank_seconds=1140, child_seconds=1170, controller_seconds=1190, queue_seconds=1200)
    require(plan['budget'] == {**earned['budget'], **durations, 'worker_seconds': durations['rank_seconds']},
            'Only coherent declared lifetime extends; physical GPUs/CPU/math/host/caps unchanged')
    original_argv = list(earned['worker_arguments_by_arm']['candidate'])
    original_argv[original_argv.index('--repeats') + 1] = '512'
    require(plan['worker_arguments_by_arm'] == {'candidate': original_argv}
            and plan['qualification_policy'] == {**earned['qualification_policy'], 'quality': QUALITY_DECLARATION},
            'Only admitted maxupdates and truthful new quality cohort; all arithmetic/objective/accuracy guards retained')
    prior = plan['current_MLP_prerequisites']
    require(review['current_MLP_prerequisites'] == prior, 'Actual current MLP prerequisite identities')
    runtime = pristine.worker.base.pinned_record(prior['runtime'], 'Current MLP runtime prerequisite')
    finite = pristine.worker.base.pinned_record(prior['finite'], 'Current MLP finite prerequisite')
    require(runtime['runtime_metadata_closure_passed'] is True and finite['passed'] is True
            and finite['tensor_integrity_passed'] is True and all(finite['gates'].values())
            and finite['job_label'] == earned['job_label']
            and finite['actual_runtime_metadata_closure'] == prior['runtime']
            and all(v is False for v in runtime['qualification'].values())
            and all(v is False for v in finite['qualification'].values()),
            'Actual current arithmetic runtime/finite prerequisites, without quality inheritance')
    if mode == 'sustained':
        screen_ref = review['integration_prerequisite']
        screen = pristine.worker.base.pinned_record(screen_ref, 'Fresh bounded allbatch6 integration gate')
        require(screen['schema'] == 'root_actual_sustained_integration_prerequisite_v2'
                and screen['passed'] is True and screen['job_label'] == read(PREPS['integration'])['job_label']
                and screen['actual_productive_updates'] == 6 and screen['actual_original_batch_indices'] == list(range(6))
                and screen['source_runtime_counts_and_cleanup_passed'] is True
                and screen['finite_state_and_terminal_passed'] is True
                and screen['executed_training_source_sha256'] == plan['source_check']['executed_training_source_sha256']
                and all(v is False for v in screen['qualification'].values()),
                'Actual all-six-batch source/runtime/count/fit/finite screen before600s; no automatic promotion')
    require(plan['endpoint_updates'] == {'candidate': 512} and plan['sustained_runtime']['mode'] == mode
            and plan['sustained_runtime']['max_updates'] == 512
            and plan['sustained_runtime']['productive_seconds_max'] == (240 if mode == 'integration' else 900),
            'Bounded all-batch6 or600-second runtime policy')
    argv = plan['worker_arguments_by_arm']['candidate']
    require(argv[argv.index('--repeats') + 1] == '512' and '--trajectory' in argv and '--export-adapters' in argv
            and all(flag not in argv for flag in ('--profile', '--capture-attention', '--quality-inputs')),
            'No profiling/capture/heldout; genuine continuous Adam and one terminal export')
    return plan


def run(mode, output):
    require(mode == 'candidate', 'Only current arithmetic candidate, no native rerun')
    plan = admission(AP)
    route = build_route(plan, output)
    primary = None
    try:
        route.run(mode, output)
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            if route.runtime.power is not None: route.runtime.power.close()
        except BaseException as secondary:
            handler = load(BINDING2, 'retained_sampler_cleanup_secondary_handler')
            handler.retain_secondaries(primary, [('sampler_cleanup', secondary)])
            if primary is None: raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--mode', choices=('candidate',))
    parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        require(args.plan in APS.values() and args.mode and args.output, 'Exact new admitted worker arguments')
        AP = args.plan; run(args.mode, args.output)
