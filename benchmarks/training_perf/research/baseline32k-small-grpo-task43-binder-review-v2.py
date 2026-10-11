"""CPU-only regression for the actual pre-admission collector snapshot seam.

Reproduce the closed v6 failure, then stop at entry to the original worker.run
before its body. Capture-route metadata is written only in a removed temporary
directory; no authority, model, episode, grader or Docker work is executed.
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
ROOT = HERE.parents[2]
PREVIOUS = HERE/'baseline32k-small-grpo-task43-binder-v1.py'
CANDIDATE = HERE/'baseline32k-small-grpo-task43-binder-v2.py'
OUTPUT = HERE/'baseline32k-small-grpo-task43-binder-review-v2.json'
WORKER = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-grpo-TRAIN43-fullcycle-v6/worker'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ref(path):
    raw = Path(path).read_bytes()
    return {'path': str(path), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def load(path):
    spec = importlib.util.spec_from_file_location('_snapshot_review_'+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def review():
    began = time.monotonic()
    require(os.sched_getaffinity(0) == {44}, 'CPU44 only')
    require('torch' not in sys.modules and 'vllm' not in sys.modules, 'No framework imports')
    sys.path.insert(0, str(HERE))
    packet_path = WORKER/'runtime-packet.json'
    packet = json.loads(packet_path.read_text())
    packet['cycle_id'] = 'CPU_RAM_TASK43_SNAPSHOT_API_REVIEW_V2'
    previous, candidate = load(PREVIOUS), load(CANDIDATE)
    native = candidate.module()
    old_entry, entry = previous.create_entry(), candidate.create_entry()
    require(candidate.SOURCE == native.SOURCE == HERE/'e2b_public_episode_v1.py'
            and candidate.UPSTREAM == native.UPSTREAM
            and native.UPSTREAM == ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task43-reset-v1/upstream-commit.json',
            'Actual native original episode and task43 upstream fields required')
    require(entry._TASK43_EPISODE == CANDIDATE and old_entry._TASK43_EPISODE == PREVIOUS
            and old_entry.collector_run.__code__ == entry.collector_run.__code__,
            'Only snapshot load path changes; original collector code stays identical')
    packet['source_sha256'][str(CANDIDATE)] = ref(CANDIDATE)['sha256']
    candidate.task_gate(packet)
    actual_log = (WORKER/'collector0.log').read_text()
    require("AttributeError: module '_e2b_context_snapshot_basis' has no attribute 'UPSTREAM'" in actual_log,
            'Retained actual first cause differs')
    parent = json.loads((WORKER/'full-cycle-parent.json').read_text())
    require(parent['status'] == 'failed' and not parent['cleanup_errors']
            and not list(WORKER.glob('attempt*')), 'No actual episode or earned row may exist')
    reached = {}

    class BeforeWorkerBody(Exception):
        pass

    def stop_before_worker(frame, event, arg):
        if event != 'call' or frame.f_code.co_name != 'run':
            return
        if frame.f_globals.get('__file__') != str(HERE/'e2b_public_episode_worker_v1.py'):
            return
        worker = frame.f_globals
        episode = worker['collect_attempt'].__globals__
        require(worker['run'].__code__ is frame.f_code, 'Actual original worker global route required')
        require(episode['ORIGINAL_EPISODE'] == candidate.SOURCE
                and episode['UPSTREAM_EVIDENCE'] == candidate.UPSTREAM
                and episode['EPISODE_SOURCE'] == CANDIDATE
                and callable(episode['verify_snapshot_reset']) and callable(episode['bind_runner']),
                'Actual compiled episode globals must carry all native snapshot fields')
        from e2b_chat_capture_eight_request_resume_20261008 import Capture
        require(worker['Capture'] is Capture, 'Actual eight-request capture binding required')
        reached.update(original_episode=str(episode['ORIGINAL_EPISODE']),
                       upstream_evidence=str(episode['UPSTREAM_EVIDENCE']),
                       episode_source=str(episode['EPISODE_SOURCE']),
                       actual_private_worker_source=worker['__file__'],
                       native_snapshot_reset_callback=True, original_runner_binding=True,
                       original_eight_request_capture_bound=True)
        raise BeforeWorkerBody()

    with tempfile.TemporaryDirectory(prefix='baseline32k-task43-snapshot-review-') as temporary:
        output = Path(temporary)/'attempt0'
        try:
            old_entry.collector_run(packet, 0, output)
        except AttributeError as exc:
            require("has no attribute 'UPSTREAM'" in str(exc), 'Unexpected old collector failure')
            old_reproduced = str(exc)
        else:
            raise ValueError('Old wrapper failure was not reproduced')
        sys.setprofile(stop_before_worker)
        try:
            entry.collector_run(packet, 0, output)
        except BeforeWorkerBody:
            pass
        finally:
            sys.setprofile(None)
        require(reached and not output.exists(), 'Stopped before original worker body and actor work')
        capture = json.loads((output.parent/(output.name+'-capture-route.json')).read_text())
        require(capture['actual_Capture_global_is_private_class']
                and capture['actual_run_globals_are_private_worker']
                and not capture['request_or_reward_arithmetic_changes'], 'Actual capture metadata binding required')
    require('torch' not in sys.modules and 'vllm' not in sys.modules, 'Review stayed framework-free')
    return {'schema': 'baseline32k_small_GRPO_task43_snapshot_API_actual_CPU_review_v2',
            'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'passed': True, 'source_review_passed': True, 'blockers': [],
            'sources': {str(p): ref(p)['sha256'] for p in
                        (PREVIOUS, CANDIDATE, Path(__file__).resolve(), native.ENTRY, native.SOURCE,
                         native.UPSTREAM, native.SELECTION, native.RESET, native.CONTROL)},
            'actual_failed_job': {'parent': ref(WORKER/'full-cycle-parent.json'),
                'collector_log': ref(WORKER/'collector0.log'), 'status': parent['status'],
                'parent_wall_seconds': parent['complete_parent_wall_seconds'],
                'first_cause': 'Versioned snapshot wrapper omitted native UPSTREAM and exposed its template as SOURCE; collector failed before an episode began.',
                'actual_attempt_directories': 0, 'earned_rewards': 0, 'genuine_learner_updates': 0,
                'actor_startup_diagnostic_is_training': False, 'cleanup_errors': parent['cleanup_errors']},
            'old_actual_collector_failure_reproduced_CPU': old_reproduced,
            'new_actual_collector_metadata_execution': reached,
            'original_collector_code_unchanged': True, 'snapshot_load_path_only_changed': True,
            'stop_boundary': 'sys.setprofile call event for the actual original private worker.run, before executing its body or admission.',
            'actual_snapshot_extraction_or_reset_executed': False,
            'temporary_capture_route_verified_and_removed': True,
            'RAM_packet_written_or_admitted': False, 'authority_or_current_gate_calls': 0,
            'genuine_actor_rollouts_generated': 0, 'model_payload_reads': 0,
            'GPU_Docker_framework_network_calls': 0, 'CPU_affinity': [44], 'RAM_limit_MiB': 512,
            'original_budget': {'requests': 8, 'generation': 512, 'tools_seconds': 30,
                                'external_collector_seconds': 360, 'episode_diagnostic_seconds': 120,
                                'parent': 3300, 'update': 900, 'restore': 180, 'combined_tokens': 32768},
            'qualification': {'numerical': False, 'pilot_training_quality': False, 'broader_quality': False},
            'root_requirements': ['Root entry7 configure loads binder-v2, with actual child routes entry7/learner7; keep old source closure immutable.',
                'PREP7 includes new binder/review/entry source pins and unchanged exact task43 selection/reset/grader and task40 consumed31+40 carry.',
                'Fresh authority and all-six exclusive lease only at dispatch; no task43 actor rows exist to reuse or reroll.',
                'This CPU seam proof supports an infrastructure retry of the same task and original seeds; it is not live admission, native restore, performance or quality evidence.'],
            'seconds': time.monotonic()-began}


def main():
    if sys.argv[1:] != ['--review']:
        print('{"default_off":true,"GPU_Docker_framework_calls":0}')
        return
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    signal.alarm(30)
    report = review()
    with OUTPUT.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'passed': True, 'path': str(OUTPUT), 'sha256': ref(OUTPUT)['sha256'],
                      'seconds': report['seconds']}))


if __name__ == '__main__':
    main()
