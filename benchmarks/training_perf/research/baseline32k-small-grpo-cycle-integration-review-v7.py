"""Default-off CPU source review of the root's assembled fresh TRAIN43 cycle.

Only a private current_gate is stubbed in RAM; no admission packet, authority,
actor, native factory, GPU or grader is executed. Existing sources stay intact.
"""
import ast
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENTRY = HERE/'baseline32k-small-grpo-cycle-entry-v7.py'
LEARNER = HERE/'baseline32k-small-grpo-cycle-learner-v7.py'
LAUNCH = HERE/'baseline32k-small-grpo-cycle-launch-v7.py'
OUTPUT = HERE/'baseline32k-small-grpo-cycle-integration-review-v7.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    spec = importlib.util.spec_from_file_location('_independent_v7_'+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cells(function):
    return dict(zip(function.__code__.co_freevars,
                    (cell.cell_contents for cell in function.__closure__ or ())))


def review():
    began = time.monotonic()
    require(os.sched_getaffinity(0) == {44}, 'Independent CPU44 source review only')
    require('torch' not in sys.modules and 'vllm' not in sys.modules, 'No framework may be imported')
    sys.path.insert(0, str(HERE))
    root_entry = load(ENTRY)
    entry = root_entry.configure()
    install_cells = cells(entry.install)
    carry, original_install = install_cells['carry'], install_cells['original_install']
    binder_outer = load(HERE/'baseline32k-small-grpo-task43-binder-v2.py')
    binder = binder_outer.module()
    carry_inner = carry.module()
    prior = carry.prior_binding()
    runtime_path = carry_inner.WORKER/'runtime-packet.json'
    packet = json.loads(runtime_path.read_text())
    packet['task_id'], packet['cycle_id'] = binder.TASK, 'CPU_RAM_SOURCE_REVIEW_TRAIN43_V5'
    packet['identity']['snapshot_sha256'] = binder.SNAPSHOT
    packet['baseline_binding'].pop('resume_epoch', None)
    packet['baseline_binding']['prior_zero_skip'] = prior
    preparation = json.loads((HERE/'baseline32k-small-grpo-cycle-preparation-v7.json').read_text())
    source_pins = dict(preparation['source_sha256'])
    source_pins.update({str(path): sha(path) for path in (ENTRY, LEARNER, LAUNCH,
                       Path(binder.__file__), Path(binder_outer.__file__), Path(carry.__file__), Path(__file__).resolve(),
                       HERE/'baseline32k-small-grpo-cycle-deadline-v2.py',
                       HERE/'baseline32k-small-grpo-cycle-counters-v1.py')})
    source_pins.update({ref['path']: ref['sha256'] for ref in prior['refs'].values()})
    packet['source_sha256'].update(source_pins)
    packet['source_sha256'][prior['resume']['path']] = prior['resume']['sha256']
    binder.task_gate(packet)
    carry.gate(packet)
    original_admission_module = entry.admission_module

    def admission_module():
        module = original_admission_module()
        module.current_gate = lambda *args, **kwargs: None
        return module

    entry.admission_module = admission_module
    counts = {'original_install': 0, 'carry_bind': 0}
    codes = {original_install.__code__: 'original_install', carry.bind.__code__: 'carry_bind'}

    def counted(frame, event, arg):
        if event == 'call' and frame.f_code in codes:
            counts[codes[frame.f_code]] += 1

    sys.setprofile(counted)
    try:
        runtime = entry.prepared(packet)
    finally:
        sys.setprofile(None)
    require(counts == {'original_install': 1, 'carry_bind': 1}, 'One real install and carry binding per parent preparation')
    scope = runtime.main.__globals__
    require(runtime.Parent._collect.__globals__ is runtime.Parent._learner_phase.__globals__ is scope,
            'Actual original child functions must resolve parent globals')
    require(scope['__file__'] == str(ENTRY) and Path(scope['LEARNER']) == LEARNER
            and Path(scope['ENTRY']) == HERE/'e2b_actor_chat_entry_v1.py'
            and scope['_offpolicy_collect'] is entry.collector_run
            and runtime.Parent._collect.__code__.co_consts.count(360) == 1
            and 120 not in runtime.Parent._collect.__code__.co_consts,
            'Root entry7/learner7 routes, actor observer and external360 deadline required')
    terminal = runtime.admission
    for name in ('original_admission', 'original', 'original_admission', 'original_admission', 'original_admission'):
        terminal = cells(terminal)[name]
    terminal = terminal.__globals__['admission']
    require('rich_3675' in terminal.__code__.co_consts and 'fastapi_9425' not in terminal.__code__.co_consts
            and 'fastapi_14301' not in terminal.__code__.co_consts, 'Actual private parent admission must target TRAIN43')
    before = dict(counts)
    sys.setprofile(counted)
    try:
        _, learner = entry.install(admission_module(), packet)
    finally:
        sys.setprofile(None)
    require({key: counts[key]-before[key] for key in counts} == {'original_install': 1, 'carry_bind': 1},
            'One original install and carry binding for a real learner phase route')
    phase = learner.prepared()
    api = learner.core()
    private = api.validate_group.func.__globals__['_private']()
    require('_resume_epoch_check' not in vars(private) and '_resume_epoch_prefix_sha256' not in vars(private),
            'Fresh task43 may not install a partial-epoch validator')
    require(phase._run_admitted.__globals__['_carry_prior_skip'] is carry_inner.carry
            and phase.core() is api and learner._task43_prior_skip_binding == (packet['cycle_id'], prior),
            'Actual learner uses the cached native core and exact carry callback')
    import e2b_eight_step_collector_v2_resume_20261008 as eight
    source = eight.episode_source(binder.module_source())
    require("import_module('baseline32k-small-grpo-task43-binder-v1')" in source
            and "import_module('baseline32k-small-grpo-cycle-reward-classification-v1')" not in source
            and 'seed=seed, max_steps=8,' in source and "'max_steps': 8, 'tool_seconds': 30" in source,
            'Only the task43 narrow candidate-error guard and original eight-step limits apply')
    collector_metadata = {}
    class BeforeOriginalWorkerBody(Exception):
        pass
    def stop_at_original_worker(frame, event, arg):
        if event != 'call' or frame.f_code.co_name != 'run' or frame.f_globals.get('__file__') != str(HERE/'e2b_public_episode_worker_v1.py'):
            return
        worker = frame.f_globals
        episode = worker['collect_attempt'].__globals__
        import e2b_chat_capture_eight_request_resume_20261008 as capture
        require(worker['run'].__code__ is frame.f_code and worker['Capture'] is capture.Capture,
                'Actual original worker/capture route required')
        require(episode['ORIGINAL_EPISODE'] == binder_outer.SOURCE == HERE/'e2b_public_episode_v1.py'
                and episode['UPSTREAM_EVIDENCE'] == binder_outer.UPSTREAM == binder.UPSTREAM
                and episode['EPISODE_SOURCE'] == Path(binder_outer.__file__)
                and callable(episode['verify_snapshot_reset']) and callable(episode['bind_runner']),
                'Actual root7 collector must expose native original episode and task43 upstream')
        collector_metadata.update(original_episode=str(episode['ORIGINAL_EPISODE']),
            upstream_evidence=str(episode['UPSTREAM_EVIDENCE']), episode_source=str(episode['EPISODE_SOURCE']),
            original_worker=worker['__file__'], root_callback_is_actual_parent_route=scope['_offpolicy_collect'] is entry.collector_run,
            snapshot_callback_and_runner_bound=True, original_eight_request_capture_bound=True)
        raise BeforeOriginalWorkerBody()
    with tempfile.TemporaryDirectory(prefix='baseline32k-root7-collector-review-') as temporary:
        output = Path(temporary)/'attempt0'
        sys.setprofile(stop_at_original_worker)
        try:
            scope['_offpolicy_collect'](packet, 0, output)
        except BeforeOriginalWorkerBody:
            pass
        finally:
            sys.setprofile(None)
        require(collector_metadata and not output.exists(), 'Original worker body or actor work must not execute')
        route = json.loads((output.parent/(output.name+'-capture-route.json')).read_text())
        require(route['actual_Capture_global_is_private_class'] and route['actual_run_globals_are_private_worker']
                and not route['request_or_reward_arithmetic_changes'], 'Actual capture metadata gate required')
    launch_code, learner_code = LAUNCH.read_text(), LEARNER.read_text()
    ast.parse(launch_code)
    ast.parse(learner_code)
    require("HERE/'baseline32k-small-grpo-cycle-entry-v7.py'" in launch_code
            and "with_name('baseline32k-small-grpo-cycle-entry-v7.py')" in learner_code,
            'Actual root launcher and learner wrapper must both dispatch entry7')
    require('torch' not in sys.modules and 'vllm' not in sys.modules, 'Review must remain framework-free')
    return {'schema': 'baseline32k_small_GRPO_entry7_actual_source_integration_review_v1',
            'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'source_review_passed': True, 'blockers': [], 'reviewed_source_sha256': source_pins,
            'actual_runtime_constructed': True,
            'only_stubbed_function': 'Each privately constructed admission_module.current_gate; RAM-only source review, no fresh/live authority claimed.',
            'fake_runtime_authority_written': False, 'RAM_packet_source': {'path': str(runtime_path), 'sha256': sha(runtime_path)},
            'RAM_packet_changes': 'Fresh review-only cycle/task43/snapshot, pop absent resume_epoch safely, add exact latest task40 prior_zero_skip with consumed31+40 and PREP6 source pins. Packet never written or admitted.',
            'actual_parent_original_install_calls': 1, 'actual_parent_carry_bind_calls': 1,
            'actual_phase_original_install_calls': 1, 'actual_phase_carry_bind_calls': 1,
            'actual_private_parent_task': 'rich_3675', 'actual_collector_child___file__': scope['__file__'],
            'actual_learner_child_route': str(scope['LEARNER']), 'actual_actor_ENTRY_preserved': str(scope['ENTRY']),
            'actual_collector_timeout_seconds': 360, 'original_diagnostic_episode_timeout_seconds': 120,
            'actual_collector_metadata_execution': collector_metadata,
            'actual_collector_stop_before_worker_body': True,
            'temporary_capture_route_verified_and_removed': True,
            'held_PREP7_missing_binder_v1_pin_added_RAM_only': str(Path(binder.__file__)) not in preparation['source_sha256'],
            'phase_budget_seconds': {'parent': 3300, 'update': 900, 'restore': 180},
            'original_step_limit': 8, 'original_generation_limit': 512, 'original_tool_seconds': 30,
            'fresh_K6_indices': list(range(6)), 'combined_context_limit': 32768,
            'cached_native_core_preserved': True, 'actual_phase_carry_callback_installed': True,
            'task31_epoch_validator_installed': False, 'task31_classifier_installed': False,
            'task43_classifier_installed': True, 'prior_zero_skip': prior,
            'prior_consumed_groups_exact': prior['consumed_groups'],
            'cached_inner_carry_callback': 'carry.module().carry',
            'prior_task31_and_task40_actor_rows_reused': False,
            'prior_resume_digest_scope': 'Earned save/native-restore receipt reused; Tensor payload not read by this review. Root must separately retain/freshly verify its exact pin before dispatch.',
            'actual_native_state_restore_performed': False, 'actor_rollouts_generated': 0,
            'framework_GPU_Docker_network_model_payload_calls': 0, 'CPU_affinity': [44], 'RAM_limit_MiB': 512,
            'seconds': time.monotonic()-began,
            'root_preparation_requirements': ['Exact all-source PREP map plus each prior ref, carry_source and resume SHA; fresh independent complete-map review.',
                'New task43 cycle ID and snapshot 7cb07e81…; same actor/checkpoint/adapter/objective/seeds and qualification held.',
                'Fresh current-boot root content/owner/lease authority only after GPUs0–5 are released; GPU6 excluded.',
                'Launch reserves all six physical UUIDs and projects only GPUs0+2; actual launch CPU affinity contains original cores0–13.',
                'Existing counter barrier/start/stop and complete-cycle/whole-job scopes remain; no partial task31 actor row reuse.'],
            'scope': 'Assembled entry/collector/learner routing source only, not root admission or performance/quality qualification.'}


def main():
    if sys.argv[1:] != ['--review']:
        print('{"default_off":true,"GPU_Docker_framework_calls":0,"root_admission":false}')
        return
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    signal.alarm(30)
    report = review()
    with OUTPUT.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'passed': report['source_review_passed'], 'path': str(OUTPUT),
                      'sha256': sha(OUTPUT), 'seconds': report['seconds']}))


if __name__ == '__main__':
    main()
