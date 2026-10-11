"""Default-off CPU source review of the root's assembled fresh TRAIN40 cycle.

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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENTRY = HERE/'baseline32k-small-grpo-cycle-entry-v5.py'
LEARNER = HERE/'baseline32k-small-grpo-cycle-learner-v5.py'
LAUNCH = HERE/'baseline32k-small-grpo-cycle-launch-v5.py'
OUTPUT = HERE/'baseline32k-small-grpo-cycle-integration-review-v5.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    spec = importlib.util.spec_from_file_location('_independent_v5_'+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cells(function):
    return dict(zip(function.__code__.co_freevars,
                    (cell.cell_contents for cell in function.__closure__ or ())))


def review():
    began = time.monotonic()
    require(os.sched_getaffinity(0) == {46}, 'Independent CPU46 source review only')
    require('torch' not in sys.modules and 'vllm' not in sys.modules, 'No framework may be imported')
    sys.path.insert(0, str(HERE))
    root_entry = load(ENTRY)
    entry = root_entry.configure()
    install_cells = cells(entry.install)
    carry, original_install = install_cells['carry'], install_cells['original_install']
    binder = load(HERE/'baseline32k-small-grpo-task40-binder-v1.py')
    prior = carry.prior_binding()
    runtime_path = carry.WORKER/'runtime-packet.json'
    packet = json.loads(runtime_path.read_text())
    packet['task_id'], packet['cycle_id'] = binder.TASK, 'CPU_RAM_SOURCE_REVIEW_TRAIN40_V5'
    packet['identity']['snapshot_sha256'] = binder.SNAPSHOT
    packet['baseline_binding'].pop('resume_epoch')
    packet['baseline_binding']['prior_zero_skip'] = prior
    source_pins = {str(path): digest for path, digest in binder.PINS.items()}
    source_pins.update({str(path): sha(path) for path in (ENTRY, LEARNER, LAUNCH,
                       Path(binder.__file__), Path(carry.__file__), Path(__file__).resolve(),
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
            'Root entry5/learner5 routes, actor observer and external360 deadline required')
    terminal = runtime.admission
    for name in ('original_admission', 'original', 'original_admission', 'original_admission', 'original_admission'):
        terminal = cells(terminal)[name]
    terminal = terminal.__globals__['admission']
    require('rich_3468' in terminal.__code__.co_consts and 'fastapi_9425' not in terminal.__code__.co_consts
            and 'fastapi_14301' not in terminal.__code__.co_consts, 'Actual private parent admission must target TRAIN40')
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
            'Fresh task40 may not install the task31 partial-epoch validator')
    require(phase._run_admitted.__globals__['_carry_prior_skip'] is carry.carry
            and phase.core() is api and learner._task40_prior_skip_binding == (packet['cycle_id'], prior),
            'Actual learner uses the cached native core and exact carry callback')
    import e2b_eight_step_collector_v2_resume_20261008 as eight
    source = eight.episode_source(binder.module_source())
    require("import_module('baseline32k-small-grpo-task40-binder-v1')" in source
            and "import_module('baseline32k-small-grpo-cycle-reward-classification-v1')" not in source
            and 'seed=seed, max_steps=8,' in source and "'max_steps': 8, 'tool_seconds': 30" in source,
            'Only the task40 narrow candidate-error guard and original eight-step limits apply')
    launch_code, learner_code = LAUNCH.read_text(), LEARNER.read_text()
    ast.parse(launch_code)
    ast.parse(learner_code)
    require("HERE/'baseline32k-small-grpo-cycle-entry-v5.py'" in launch_code
            and "with_name('baseline32k-small-grpo-cycle-entry-v5.py')" in learner_code,
            'Actual root launcher and learner wrapper must both dispatch entry5')
    require('torch' not in sys.modules and 'vllm' not in sys.modules, 'Review must remain framework-free')
    return {'schema': 'baseline32k_small_GRPO_entry5_actual_source_integration_review_v1',
            'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'source_review_passed': True, 'blockers': [], 'reviewed_source_sha256': source_pins,
            'actual_runtime_constructed': True,
            'only_stubbed_function': 'Each privately constructed admission_module.current_gate; RAM-only source review, no fresh/live authority claimed.',
            'fake_runtime_authority_written': False, 'RAM_packet_source': {'path': str(runtime_path), 'sha256': sha(runtime_path)},
            'RAM_packet_changes': 'Fresh review-only cycle/task/snapshot, remove resume_epoch, add exact prior_zero_skip and source pins. Packet never written or admitted.',
            'actual_parent_original_install_calls': 1, 'actual_parent_carry_bind_calls': 1,
            'actual_phase_original_install_calls': 1, 'actual_phase_carry_bind_calls': 1,
            'actual_private_parent_task': 'rich_3468', 'actual_collector_child___file__': scope['__file__'],
            'actual_learner_child_route': str(scope['LEARNER']), 'actual_actor_ENTRY_preserved': str(scope['ENTRY']),
            'actual_collector_timeout_seconds': 360, 'original_diagnostic_episode_timeout_seconds': 120,
            'phase_budget_seconds': {'parent': 3300, 'update': 900, 'restore': 180},
            'original_step_limit': 8, 'original_generation_limit': 512, 'original_tool_seconds': 30,
            'fresh_K6_indices': list(range(6)), 'combined_context_limit': 32768,
            'cached_native_core_preserved': True, 'actual_phase_carry_callback_installed': True,
            'task31_epoch_validator_installed': False, 'task31_classifier_installed': False,
            'task40_classifier_installed': True, 'prior_zero_skip': prior,
            'prior_resume_digest_scope': 'Earned save/native-restore receipt reused; Tensor payload not read by this review. Root must separately retain/freshly verify its exact pin before dispatch.',
            'actual_native_state_restore_performed': False, 'actor_rollouts_generated': 0,
            'framework_GPU_Docker_network_model_payload_calls': 0, 'CPU_affinity': [46], 'RAM_limit_MiB': 512,
            'seconds': time.monotonic()-began,
            'root_preparation_requirements': ['Exact all-source PREP map plus each prior ref, carry_source and resume SHA; fresh independent complete-map review.',
                'New task40 cycle ID and snapshot d3463cbf…; same actor/checkpoint/adapter/objective/seeds and qualification held.',
                'Fresh current-boot root content/owner/lease authority only after GPUs0–5 are released; GPU6 excluded.',
                'Launch reserves all six physical UUIDs and projects only GPUs0+2; actual launch CPU affinity contains original cores0–13.',
                'Existing counter barrier/start/stop and complete-cycle/whole-job scopes remain; no partial task31 actor row reuse.'],
            'scope': 'Assembled entry/collector/learner routing source only, not root admission or performance/quality qualification.'}


def main():
    if sys.argv[1:] != ['--review']:
        print('{"default_off":true,"GPU_Docker_framework_calls":0,"root_admission":false}')
        return
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    signal.alarm(90)
    report = review()
    with OUTPUT.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'passed': report['source_review_passed'], 'path': str(OUTPUT),
                      'sha256': sha(OUTPUT), 'seconds': report['seconds']}))


if __name__ == '__main__':
    main()
