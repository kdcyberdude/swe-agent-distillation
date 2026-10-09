"""Held retained-byte action journal semantic/crash-prefix and IO screen."""
import ast
import hashlib
import json
import os
from pathlib import Path
import time
from types import FunctionType

import grpo31_SHARED_BASE_retained_CPU_readout_resume_20261008 as original
import grpo31_ACTING_observer_profile_CPU_stage_analysis_resume_20261009 as qualified
import grpo31_ACTING_observer_profile_action_journal_resume_20261009 as journal

HERE, ROOT = original.HERE, original.ROOT
PREFIX = 'grpo31-ACTING-observer-profile-CPU-journal-screen-'
PREP = HERE/(PREFIX+'ready-preparation-v1.json')
ACTUAL = HERE/(PREFIX+'admitted-plan-v1.json')
OUTPUT = HERE/(PREFIX+'result-v1.json')
require, sha, read = original.require, original.sha, original.read


def exact_actions(plan, result, retained):
    actions = []
    for position, action in enumerate(plan['fixture']):
        require([row['kind'] for row in action] == list(journal.KINDS), 'Three original record kinds/order')
        records = []
        for row in action:
            path = Path(row['path'])
            require(path.parent == Path(retained['artifact'])/'capture'
                and result['late_sealed_source_sha256'].get(str(path)) == sha(path) == row['sha256'],
                'Original source-qualified represented bytes')
            raw = path.read_bytes(); receipt = json.loads(raw)
            require(raw == journal.canonical(receipt) and receipt['position'] == position
                and receipt['native_request_id'] == result['ACTING']['native_request_id'],
                'Exact original record serialization/position/request')
            records.append(dict(kind=row['kind'], name=path.name, payload=raw))
        raw, worker, committed = (json.loads(row['payload']) for row in records)
        require(raw['selected_token_id'] == worker['sampled_token_id'] == committed['selected_token_id']
            == result['ACTING']['generated_token_ids'][position]
            and raw['current_native_logprob'] == committed['current_native_logprob']
            and committed['raw_current_receipt'] == records[0]['name']
            and committed['raw_current_receipt_sha256'] == hashlib.sha256(records[0]['payload']).hexdigest(),
            'Same selected token/CURRENT and actual raw read-after-write SHA join')
        actions.append(records)
    require(len(actions) == 32, 'Fixed bounded first32-action fixture; no outcome selection')
    return actions


def crash_checks(actions, binding):
    encoded = []; previous = journal.ZERO
    for sequence, records in enumerate(actions):
        frame, previous = journal.frame(sequence, previous, binding, records); encoded.append(frame)
    recovered, error = journal.recover(b''.join(encoded), binding)
    require(error is None and [row['records'] for row in recovered] == actions,
        'Exact represented payloads recovered in sequence without reconstruction')
    first_two = encoded[0]+encoded[1]; boundaries = {0, len(encoded[0]), len(first_two)}
    for cut in range(len(first_two)+1):
        prefix, failure = journal.recover(first_two[:cut], binding)
        earned = int(cut >= len(encoded[0]))+int(cut == len(first_two))
        require(len(prefix) == earned and (failure is None) == (cut in boundaries),
            'Every byte truncation preserves only complete earlier frames and retains the tail failure')
    mutations = [0, len(journal.MAGIC), len(encoded[0])//2, len(encoded[0])-len(journal.COMMIT)-1, len(encoded[0])-1]
    for offset in mutations:
        bad = bytearray(encoded[0]); bad[offset] ^= 1
        prefix, failure = journal.recover(bytes(bad), binding)
        require(not prefix and failure is not None, 'Magic/length/payload/checksum/commit corruption rejected')
    for bad in (encoded[0]+encoded[0], encoded[1]+encoded[0]):
        prefix, failure = journal.recover(bad, binding)
        require(failure is not None and len(prefix) <= 1, 'Duplicate or reordered action sequence retained as failure')
    prefix, failure = journal.recover(encoded[0], dict(binding, source_contract='wrong'))
    require(not prefix and failure is not None, 'Different source binding rejected')
    return encoded, dict(exact_original_bytes_and_token_CURRENT_read_after_write_join=True,
        byte_truncations_checked=len(first_two)+1, corruption_checks=len(mutations),
        duplicated_reordered_and_wrong_source_frames_rejected=True,
        recovery_is_materialization_of_retained_exact_bytes_not_native_replay=True,
        complete_frame_alone_proves_fsync_return_or_external_action=False)


def write_all(fd, payload):
    view = memoryview(payload)
    while view:
        amount = os.write(fd, view)
        require(amount > 0, 'Progress writing exact frame'); view = view[amount:]


def original_writer():
    source = ROOT/'grpo_workstation_lab/adapters/vllm30_capture_tap_v1.py'
    node = next(node for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == '_write')
    namespace = dict(Path=Path, hashlib=hashlib, os=os, json=json)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['_write']


def IO_screen(actions, encoded, result, scratch, binding):
    require(not scratch.exists() and scratch.parent == HERE and not scratch.is_symlink(), 'Fresh CPU operation scratch')
    scratch.mkdir(mode=0o700); runs = []; saved = os.environ.get('GRPO_LAB_CAPTURE_DIR')
    total = sum(sum(len(row['payload']) for row in records) for records in actions)
    require((total+sum(map(len, encoded)))*4 <= 16*2**20, 'Bounded16MiB source-fixture IO cost')
    try:
        for index, backend in enumerate(('original', 'journal', 'journal', 'original')):
            folder = scratch/f'{index}-{backend}'; folder.mkdir(mode=0o700)
            os.environ['GRPO_LAB_CAPTURE_DIR'] = str(folder); journal_fd = None
            began = time.perf_counter_ns(); barriers = 0
            if backend == 'journal':
                journal_fd = os.open(folder/'complete-actions.journal', os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
                os.fsync(journal_fd); directory_fd = os.open(folder, os.O_RDONLY|os.O_DIRECTORY)
                try: os.fsync(directory_fd)
                finally: os.close(directory_fd)
                barriers += 2  # Durable journal name before the first action.
            writer = original_writer()
            previous = journal.ZERO
            try:
                for position, records in enumerate(actions):
                    represented = []
                    for row in records:
                        if backend == 'original':
                            writer(row['kind'], result['ACTING']['native_request_id'], position, json.loads(row['payload'])); barriers += 1
                        else:
                            payload = journal.canonical(json.loads(row['payload']))
                            represented.append(dict(row, payload=payload))
                            fd = os.open(folder/row['name'], os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
                            try: write_all(fd, payload)
                            finally: os.close(fd)
                    if backend == 'journal':
                        # The original CURRENT committed record already contains
                        # the exact raw file SHA; staged bytes are readable now.
                        require(sha(folder/records[0]['name']) == hashlib.sha256(records[0]['payload']).hexdigest(), 'Raw read-after-write dependency remains served')
                        packet, previous = journal.frame(position, previous, binding, represented)
                        require(packet == encoded[position], 'Actual timed framing preserves exact represented source bytes')
                        write_all(journal_fd, packet); os.fsync(journal_fd); barriers += 1
                        # Native integration must return its output only after
                        # this successful fsync; this CPU operation emits none.
            finally:
                if journal_fd is not None: os.close(journal_fd)
            elapsed = (time.perf_counter_ns()-began)/1e9
            if backend == 'journal':
                recovered, tail = journal.recover((folder/'complete-actions.journal').read_bytes(), binding)
                require(tail is None and [row['records'] for row in recovered] == actions, 'Durable authoritative journal bytes match every original record')
                for records in actions:
                    for row in records: require((folder/row['name']).read_bytes() == row['payload'], 'Same materialized original bytes')
            runs.append(dict(backend=backend, actions=32, records=96, elapsed_seconds=elapsed, fsync_calls=barriers,
                original_individual_return_durability_preserved=backend == 'original',
                new_complete_action_durability_contract=backend == 'journal'))
    finally:
        if saved is None: os.environ.pop('GRPO_LAB_CAPTURE_DIR', None)
        else: os.environ['GRPO_LAB_CAPTURE_DIR'] = saved
    totals = {name: sum(run['elapsed_seconds'] for run in runs if run['backend'] == name) for name in ('original', 'journal')}
    return dict(runs=runs, journal_speedup_descriptive_only=totals['original']/totals['journal'],
        controlled_IO_or_GPU_performance_isolation=False, native_or_whole_cycle_speedup_unmeasured=True)


def assess(plan):
    result, retained = qualified.closed_cpu(plan['strict_control_CPU'])
    require(result['mode'] == 'original_control', 'Exact qualified immutable BASE ACTING control')
    actions = exact_actions(plan, result, retained)
    encoded, proof = crash_checks(actions, plan['source_binding'])
    screen = IO_screen(actions, encoded, result, Path(plan['private_scratch']), plan['source_binding'])
    return dict(schema='ACTING_retained_exact_record_action_journal_CPU_screen_v1',
        status='ACTION_JOURNAL_RETAINED_BYTE_SEMANTIC_CRASH_PREFIX_SCREENED', semantic_crash_prefix=proof,
        operation_screen=screen, private_scratch=plan['private_scratch'], strict_control_CPU=plan['strict_control_CPU'],
        same_selected_CURRENT_math_sampling_q_objective_and_terminal_inputs=True,
        individual_intermediate_file_fsync_order_changed_explicitly=True,
        candidate_native_fsync_before_worker_output_return_not_yet_earned=True,
        first_partial_or_corrupt_frame_retained=True, new_native_GPU_calls_or_episodes=0,
        GPU_HTTP_framework_service_calls=0, performance_qualified=False, optimizer_admission=False,
        K6_admission=False, full_policy_quality_or_hardware_limit_authority=False)


def main():
    namespace = dict(original.__dict__, __file__=str(Path(__file__).resolve()), PREP=PREP, ACTUAL=ACTUAL, assess=assess)
    for name in ('admission', 'main'):
        function = original.__dict__[name]
        namespace[name] = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    namespace['main']()


if __name__ == '__main__': main()
