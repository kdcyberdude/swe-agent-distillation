"""Review the actual original task46 collector and learner seams on CPU only.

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
BINDER = HERE/'baseline32k-small-grpo-task46-binder-v1.py'
CARRY = HERE/'baseline32k-small-grpo-task46-carry-state-v1.py'
OUTPUT = HERE/'baseline32k-small-grpo-task46-binding-review-v1.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ref(path):
    path = Path(path)
    require(path.stat().st_size <= 2**20, 'Compact source/metadata only')
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def load(path):
    spec = importlib.util.spec_from_file_location('_task46_review_'+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def review():
    began = time.monotonic()
    require(os.sched_getaffinity(0) == {44}, 'CPU44 source proof only')
    sys.path.insert(0, str(HERE))
    binder, carry = load(BINDER), load(CARRY)
    native, state = binder.module(), carry.module()
    binder.source()
    carry.source()
    for name in ('runtime-packet.json', 'full-cycle-parent.json', 'update/learner-result.json',
                 'restore/learner-result.json', 'update/state.json', 'update/prior-skip-carry.json'):
        ref(state.WORKER/name)
    prior = carry.prior_binding()
    require(prior['optimizer_steps'] == 0 and len(prior['consumed_groups']) == 3
            and prior['consumed_groups'] == state.CONSUMED
            and prior['task_id'] == 'rich_3675', 'Exact consumed31+40+43 zero-skip state required')
    packet_path = state.WORKER/'runtime-packet.json'
    packet = json.loads(packet_path.read_text())
    packet['task_id'], packet['cycle_id'] = native.TASK, 'CPU_RAM_SOURCE_REVIEW_TRAIN46'
    packet['identity']['snapshot_sha256'] = native.SNAPSHOT
    packet['baseline_binding'].pop('resume_epoch', None)
    packet['baseline_binding']['prior_zero_skip'] = prior
    sources = {str(path): ref(path)['sha256'] for path in (
        BINDER, CARRY, Path(__file__).resolve(), binder.TEMPLATE, carry.TEMPLATE,
        HERE/'baseline32k-small-grpo-task40-carry-state-v1.py',
        HERE/'baseline32k-small-grpo-cycle-deadline-v2.py',
        native.SOURCE, native.UPSTREAM, native.SELECTION, native.RESET, native.CONTROL)}
    packet['source_sha256'].update(sources)
    packet['source_sha256'].update({value['path']: value['sha256'] for value in prior['refs'].values()})
    packet['source_sha256'][prior['resume']['path']] = prior['resume']['sha256']
    binder.task_gate(packet)
    carry.gate(packet)
    entry = binder.create_entry()
    require(entry._TASK46_EPISODE == BINDER and binder.SOURCE == native.SOURCE
            and binder.UPSTREAM == native.UPSTREAM, 'Actual public snapshot fields required')
    original_install, original_admission = entry.install, entry.admission_module

    def admission_module():
        module = original_admission()
        module.current_gate = lambda *args, **kwargs: None
        return module

    def install(module, value):
        admission, learner = original_install(module, value)
        return admission, carry.bind(learner, value)

    entry.install, entry.admission_module = install, admission_module
    counts = dict(original_install=0, carry_bind=0)
    codes = {original_install.__code__: 'original_install', carry.bind.__code__: 'carry_bind'}

    def count_calls(frame, event, arg):
        if event == 'call' and frame.f_code in codes:
            counts[codes[frame.f_code]] += 1

    deadline = load(HERE/'baseline32k-small-grpo-cycle-deadline-v2.py')
    sys.setprofile(count_calls)
    try:
        runtime = deadline.bind(entry.prepared(packet), packet)
    finally:
        sys.setprofile(None)
    require(counts == dict(original_install=1, carry_bind=1), 'Exactly one parent install and carry binding')
    scope = runtime.main.__globals__
    require(runtime.Parent._collect.__globals__ is runtime.Parent._learner_phase.__globals__ is scope
            and scope['_offpolicy_collect'] is entry.collector_run
            and 360 in runtime.Parent._collect.__code__.co_consts
            and 120 not in runtime.Parent._collect.__code__.co_consts,
            'Original parent collector/phase globals and360-second lifetime required')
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
            and learner._task46_prior_skip_binding == (packet['cycle_id'], prior)
            and phase.core() is api, 'Actual native phase contains exactly one prior-state insertion')
    private = api.validate_group.func.__globals__['_private']()
    require('_resume_epoch_check' not in vars(private), 'Fresh task46 cannot reuse partial actor epochs')
    import e2b_eight_step_collector_v2_resume_20261008 as eight
    source = eight.episode_source(binder.module_source())
    require("import_module('baseline32k-small-grpo-task46-binder-v1')" in source
            and 'seed=seed, max_steps=8,' in source and "'max_steps': 8, 'tool_seconds': 30" in source,
            'Original task46 candidate guard and eight-step/tool limits required')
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

    with tempfile.TemporaryDirectory(prefix='baseline32k-task46-source-review-') as temporary:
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
    require('torch' not in sys.modules and 'vllm' not in sys.modules, 'No framework imports allowed')
    return dict(schema='baseline32k_small_GRPO_task46_actual_public_interface_CPU_review_v1',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), source_review_passed=True,
        blockers=[], reviewed_source_sha256=sources, task_number=46, instance_id=native.TASK,
        actual_parent_runtime_constructed=True, actual_original_collector_worker_entry=reached,
        actual_worker_body_executed=False, temporary_capture_route_verified_and_removed=True,
        parent_original_install_calls=1, parent_carry_bind_calls=1,
        phase_original_install_calls=1, phase_carry_bind_calls=1,
        actual_native_learner_carry_insertions=1, cached_native_core_preserved=True,
        prior_zero_skip=prior, exact_consumed_task_numbers=[31,40,43], prior_actor_rows_reused=False,
        actual_native_restore_executed=False, tensor_or_model_payload_reads=0,
        only_stubbed_function='Private admission_module.current_gate in RAM',
        RAM_packet_written_or_admitted=False, authority_GPU_Docker_framework_network_calls=0,
        root_dispatch_authority=False, default_off=True, CPU_affinity=[44], RAM_limit_MiB=512,
        external_collector_seconds=360, original_diagnostic_seconds=120,
        original_phase_seconds=dict(parent=3300,update=900,restore=180),
        original_requests=8, generation_limit=512, tool_seconds=30, combined_context_cap=32768,
        qualification=dict(numerical=False,pilot_training_quality=False,broader_quality=False),
        root_requirements=['Root new entry/learner/launch must compose binder.create_entry + carry.bind once and deadline-v2; bind actual child __file__/LEARNER routes to new wrappers.',
            'Include complete unchanged original closure, both new leaves/review, original task40 binder/carry and task43 carry template, all new controls and each exact prior compact ref/resume digest in new PREP.',
            'Fresh root current-content/owner/lease admission only after exclusive all-six resources become available; this RAM-only proof is not admission.',
            'Preserve zero-variance skip, actual q/rewards/seeds/precision and independent numerical/quality holds. No prior group or earned actor reward is reused.'],
        seconds=time.monotonic()-began)


if __name__ == '__main__':
    if sys.argv[1:] != ['--review']:
        print('{"default_off":true,"GPU_Docker_framework_calls":0}')
    else:
        resource.setrlimit(resource.RLIMIT_AS, (512*2**20,512*2**20))
        signal.alarm(30)
        value = review()
        OUTPUT.open('x').write(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(passed=True,seconds=value['seconds'],output=str(OUTPUT),sha256=ref(OUTPUT)['sha256'])))
