"""Prove actual task49 controller, collector and learner child routes on CPU only.

Only private current_gate is replaced in RAM. Stop the real original collector
at worker.run entry, before admission, actor, Docker or episode body execution.
"""
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
BINDER = HERE/'baseline32k-small-grpo-task49-binder-v1.py'
CARRY = HERE/'baseline32k-small-grpo-task49-carry-state-v1.py'
ENTRY = HERE/'baseline32k-small-grpo-cycle-entry-v13.py'
LEARNER = HERE/'baseline32k-small-grpo-cycle-learner-v13.py'
LAUNCH = HERE/'baseline32k-small-grpo-cycle-launch-v13.py'
PACKET = HERE/'baseline32k-small-grpo-cycle-packet-HELD-v12.json'
OUTPUT = HERE/'baseline32k-small-grpo-cycle-integration-proof-v13.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ref(path):
    path = Path(path)
    require(path.stat().st_size <= 2**20, 'Compact source/metadata only')
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def load(path):
    spec = importlib.util.spec_from_file_location('_task49_review_'+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def review():
    began = time.monotonic()
    require(os.sched_getaffinity(0) == {42}, 'CPU42 source proof only')
    sys.path.insert(0, str(HERE))
    binder = load(BINDER)
    root = load(ENTRY)
    entry = root.configure()
    install_cells = dict(zip(entry.install.__code__.co_freevars,
        (cell.cell_contents for cell in entry.install.__closure__)))
    carry = install_cells['carry']
    native, state = binder, carry.module()
    carry.source()
    for name in ('runtime-packet.json', 'full-cycle-parent.json', 'update/learner-result.json',
                 'restore/learner-result.json', 'update/state.json', 'update/prior-skip-carry.json'):
        ref(state.WORKER/name)
    prior = carry.prior_binding()
    require(prior['optimizer_steps'] == 0 and len(prior['consumed_groups']) == 5
            and prior['consumed_groups'] == state.CONSUMED
            and prior['task_id'] == 'requests_7328', 'Exact consumed31+40+43+46+47 zero-skip state required')
    packet_path = PACKET
    ref(packet_path)
    packet = json.loads(packet_path.read_text())
    require('current_boot_authority' not in packet and packet['default_off']
            and not packet['dispatch_admitted'], 'Unadmitted held packet only')
    packet['task_id'], packet['cycle_id'] = native.TASK, 'CPU_RAM_SOURCE_REVIEW_TRAIN49'
    packet['identity']['snapshot_sha256'] = native.SNAPSHOT
    packet['baseline_binding'].pop('resume_epoch', None)
    packet['baseline_binding']['prior_zero_skip'] = prior
    sources = {str(path): ref(path)['sha256'] for path in (
        BINDER, CARRY, ENTRY, LEARNER, LAUNCH, PACKET, Path(__file__).resolve(), HERE/'baseline32k-small-grpo-task40-binder-v1.py', carry.TEMPLATE,
        HERE/'baseline32k-small-grpo-task40-carry-state-v1.py',
        HERE/'baseline32k-small-grpo-cycle-deadline-v2.py',
        native.SOURCE, native.UPSTREAM, native.SELECTION, native.RESET, native.CONTROL)}
    extra=json.loads((HERE/'baseline32k-small-grpo-task49-binding-PREP-v1.json').read_text())['source_sha256']
    packet['source_sha256'].update(extra)
    packet['source_sha256'].update(sources)
    packet['source_sha256'].update({value['path']: value['sha256'] for value in prior['refs'].values()})
    packet['source_sha256'][prior['resume']['path']] = prior['resume']['sha256']
    binder.task_gate(packet)
    carry.gate(packet)
    require(entry._TASK49_EPISODE == BINDER and binder.SOURCE == native.SOURCE
            and binder.UPSTREAM == native.UPSTREAM, 'Actual public snapshot fields required')
    original_install = install_cells['original_install']
    original_admission = entry.admission_module

    def admission_module():
        module = original_admission()
        module.current_gate = lambda *args, **kwargs: None
        return module

    entry.admission_module = admission_module
    counts = dict(original_install=0, carry_bind=0)
    codes = {original_install.__code__: 'original_install', carry.bind.__code__: 'carry_bind'}

    def count_calls(frame, event, arg):
        if event == 'call' and frame.f_code in codes:
            counts[codes[frame.f_code]] += 1

    sys.setprofile(count_calls)
    try:
        runtime = entry.prepared(packet)
    finally:
        sys.setprofile(None)
    require(counts == dict(original_install=1, carry_bind=1), 'Exactly one parent install and carry binding')
    scope = runtime.main.__globals__
    require(runtime.Parent._collect.__globals__ is runtime.Parent._learner_phase.__globals__ is scope
            and scope['_offpolicy_collect'] is entry.collector_run
            and 360 in runtime.Parent._collect.__code__.co_consts
            and 120 not in runtime.Parent._collect.__code__.co_consts,
            'Original parent collector/phase globals and360-second lifetime required')
    require(scope['__file__'] == str(ENTRY) and Path(scope['LEARNER']) == LEARNER
            and Path(scope['ENTRY']) == HERE/'e2b_actor_chat_entry_v1.py',
            'Actual parent collector and learner child paths must resolve entry13/learner13')
    terminal = runtime.admission
    for name in ('original_admission','original','original_admission','original_admission','original_admission'):
        closure = dict(zip(terminal.__code__.co_freevars,
            (cell.cell_contents for cell in terminal.__closure__ or ())))
        terminal = closure[name]
    terminal = terminal.__globals__['admission']
    require('fastapi_11355' in terminal.__code__.co_consts and 'requests_7328' not in terminal.__code__.co_consts,
            'Actual terminal parent admission must target fresh task49')
    before = dict(counts)
    sys.setprofile(count_calls)
    try:
        _, learner = entry.install(admission_module(), packet)
    finally:
        sys.setprofile(None)
    require({key: counts[key]-before[key] for key in counts} == dict(original_install=1, carry_bind=1),
            'Exactly one real phase install and carry binding')
    phase, api = learner.prepared(), learner.core()
    require(phase._run_admitted.__globals__['_carry_prior_skip'] is state.carry
            and phase._run_admitted.__code__.co_names.count('_carry_prior_skip') == 1
            and learner._task49_prior_skip_binding == (packet['cycle_id'], prior)
            and phase.core() is api, 'Actual native phase contains exactly one prior-state insertion')
    private = api.validate_group.func.__globals__['_private']()
    require('_resume_epoch_check' not in vars(private), 'Fresh task49 cannot reuse partial actor epochs')
    import e2b_eight_step_collector_v2_resume_20261008 as eight
    source = eight.episode_source(binder.module_source())
    require("import_module('baseline32k-small-grpo-task49-binder-v1')" in source
            and 'seed=seed, max_steps=8,' in source and "'max_steps': 8, 'tool_seconds': 30" in source,
            'Original task49 candidate guard and eight-step/tool limits required')
    reached = {}

    class BeforeWorkerBody(Exception):
        pass

    def stop_at_worker(frame, event, arg):
        if event != 'call' or frame.f_code.co_name != 'run' or frame.f_globals.get('__file__') != str(HERE/'e2b_public_episode_worker_v1.py'):
            return
        worker, episode = frame.f_globals, frame.f_globals['collect_attempt'].__globals__
        from e2b_chat_capture_eight_request_resume_20261008 import Capture
        require(worker['run'].__code__ is frame.f_code and worker['Capture'] is Capture
                and episode['ORIGINAL_EPISODE'] == binder.SOURCE
                and episode['UPSTREAM_EVIDENCE'] == binder.UPSTREAM
                and episode['EPISODE_SOURCE'] == BINDER
                and callable(episode['verify_snapshot_reset']) and callable(episode['bind_runner']),
                'Actual original collector must resolve public native snapshot and worker fields')
        reached.update(original_episode=str(episode['ORIGINAL_EPISODE']),
                       upstream=str(episode['UPSTREAM_EVIDENCE']), snapshot_source=str(episode['EPISODE_SOURCE']),
                       worker=worker['__file__'], original_capture_bound=True)
        raise BeforeWorkerBody()

    with tempfile.TemporaryDirectory(prefix='baseline32k-task49-source-review-') as temporary:
        output = Path(temporary)/'attempt0'
        sys.setprofile(stop_at_worker)
        try:
            scope['_offpolicy_collect'](packet, 0, output)
        except BeforeWorkerBody:
            pass
        finally:
            sys.setprofile(None)
        require(reached and not output.exists(), 'Must stop before worker body/admission or actor work')
        route_path = output.parent/(output.name+'-capture-route.json')
        ref(route_path)
        route = json.loads(route_path.read_text())
        require(route['actual_Capture_global_is_private_class'] and route['actual_run_globals_are_private_worker']
                and not route['request_or_reward_arithmetic_changes'], 'Original capture route must be intact')
    require("HERE/'baseline32k-small-grpo-cycle-entry-v13.py'" in LAUNCH.read_text()
            and "with_name('baseline32k-small-grpo-cycle-entry-v13.py')" in LEARNER.read_text(),
            'Actual launcher and learner sources must route the same parent entry13')
    require('torch' not in sys.modules and 'vllm' not in sys.modules, 'No framework imports allowed')
    return dict(schema='baseline32k_small_GRPO_entry13_actual_controller_public_interface_CPU_proof_v1',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), passed=True, controller_public_interface_passed=True, complete_map_source_review_passed=False,
        blockers=[], freshly_checked_compact_source_sha256=sources, task_number=49, instance_id=native.TASK,
        actual_parent_runtime_constructed=True, actual_original_collector_worker_entry=reached,
        actual_parent_collector_child_path=scope['__file__'], actual_parent_learner_child_path=str(scope['LEARNER']),
        actual_launcher_entry_path=str(ENTRY), original_actor_ENTRY_preserved=str(scope['ENTRY']),
        actual_terminal_parent_task='fastapi_11355', RAM_packet_source=ref(PACKET),
        actual_worker_body_executed=False, temporary_capture_route_verified_and_removed=True,
        parent_original_install_calls=1, parent_carry_bind_calls=1,
        phase_original_install_calls=1, phase_carry_bind_calls=1,
        actual_native_learner_carry_insertions=1, cached_native_core_preserved=True,
        prior_zero_skip=prior, exact_consumed_task_numbers=[31,40,43,46,47], prior_actor_rows_reused=False,
        actual_native_restore_executed=False, tensor_or_model_payload_reads=0,
        only_stubbed_function='Private admission_module.current_gate in RAM',
        RAM_packet_written_or_admitted=False, authority_GPU_Docker_framework_network_calls=0,
        root_dispatch_authority=False, default_off=True, CPU_affinity=[42], RAM_limit_MiB=1024,
        external_collector_seconds=360, original_diagnostic_seconds=120,
        original_phase_seconds=dict(parent=3300,update=900,restore=180),
        original_requests=8, generation_limit=512, tool_seconds=30, combined_context_cap=32768,
        qualification=dict(numerical=False,pilot_training_quality=False,broader_quality=False),
        root_requirements=['Actual entry13/learner13/launch13 routes proved; root must independently review the full prepared source map and retain exact original algorithms before fresh admission.',
            'Include complete unchanged original closure, both new leaves/review, original task40 binder/carry and task43 carry template, all new controls and each exact prior compact ref/resume digest in new PREP.',
            'Fresh root current-content/owner/lease admission only after exclusive all-six resources become available; this RAM-only proof is not admission.',
            'Preserve zero-variance skip, actual q/rewards/seeds/precision and independent numerical/quality holds. No prior group or earned actor reward is reused.'],
        scope='Actual controller/public collector/native learner child-path source proof only. Inherited full pins not freshly rescanned; no root source promotion/admission or native state restore.',
        seconds=time.monotonic()-began)


if __name__ == '__main__':
    if sys.argv[1:] != ['--review']:
        print('{"default_off":true,"GPU_Docker_framework_calls":0}')
    else:
        resource.setrlimit(resource.RLIMIT_AS, (1024*2**20,1024*2**20))
        signal.alarm(30)
        value = review()
        OUTPUT.open('x').write(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(passed=True,seconds=value['seconds'],output=str(OUTPUT),sha256=ref(OUTPUT)['sha256'])))
