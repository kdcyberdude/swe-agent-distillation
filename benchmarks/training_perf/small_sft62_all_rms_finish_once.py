"""Bounded no-retry continuation from actual RMS model cost to original qualification."""
from datetime import datetime, timezone
import ctypes
import hashlib
import inspect
import os
from pathlib import Path
import select
import time

import small_sft62_continue_once as shared
import small_sft62_qualify_once as qualification
from small_sft62_residual_finish_once import status
from small_sft62_sustained_worker import replace_exact


def validate_bindings(output, *, expected=1):
    for rank in range(6):
        proof = shared.read(output/f'rank{rank}.residual-rms.json')
        if not proof['owner_restored'] or len(proof['bindings']) != expected:
            raise ValueError('Actual restored RMS binding required')
        for binding in proof['bindings']:
            if (not binding['enabled'] or not binding['restored'] or binding['root_pre_attention_fused']
                    or set(binding['pre']) != {'attention','MLP'}
                    or set(binding['post']) != {'attention','MLP','PLE'}):
                raise ValueError('All-six original RMS branch/root-fanout contract failed')


if __name__ == '__main__':
    deadline = time.monotonic()+14400
    path = shared.OUTPUT/'all_device_RMS_finish_once_v2.json'
    state = dict(pid=os.getpid(),phase='waiting_model_gate',strict_milestone_qualified=False,
        started_utc=datetime.now(timezone.utc).isoformat(),
        criteria=str(shared.OUTPUT/'qualification_criteria_v2.json'))
    shared.write(path,state)
    def terminal(directory):
        receipt = shared.wait_receipt(directory,deadline)
        status('all_device_'+directory.name+'_completion')
        if receipt.get('exit_code') != 0:
            raise ValueError('Prerequisite failed; preserve and stop: '+directory.name)
        return receipt
    def enqueue(name,evidence):
        if status('all_device_'+name+'_admission').get('paused'):
            raise ValueError('New intentional queue pause; do not resume implicitly')
        return qualification.enqueue(name,evidence)
    try:
        model = shared.QUEUE/'jobs/small-sft62-all-device-RMS-gated-model-20261019-v1'
        # Its parent waits for an existing actual-VJP receipt; wait for creation
        # outside the queue so no CPU slot is held across that GPU prerequisite.
        lib = ctypes.CDLL(None,use_errno=True)
        descriptor = lib.inotify_init1(0x800 | 0x80000)
        if descriptor < 0 or lib.inotify_add_watch(descriptor,str(shared.OUTPUT).encode(),0x100 | 0x80 | 0x8) < 0:
            raise OSError(ctypes.get_errno(),'inotify watch')
        try:
            while not model.exists():
                parent = shared.read(shared.OUTPUT/'attention_and_RMS_finish_v4.json')
                if parent['phase'] == 'stopped':
                    raise ValueError('Actual numerical parent stopped: '+parent.get('error','unknown'))
                if time.monotonic() >= deadline:
                    raise TimeoutError('Bounded model admission wait expired')
                select.select([descriptor],[],[],min(45,deadline-time.monotonic()))
                try:
                    os.read(descriptor,65536)
                except BlockingIOError:
                    pass
        finally:
            os.close(descriptor)
        terminal(model)
        if not shared.read(model/'worker/result.json')['performance_gate_passed']:
            raise ValueError('All-six model materiality/drift gate failed; no observed/600 admission')
        cpu = shared.QUEUE/'jobs/small-sft62-all-device-RMS-continuation-CPU-20261019-v1'
        terminal(cpu)
        if not shared.read(cpu/'worker/result.json')['passed']:
            raise ValueError('Original observer/producer CPU proof failed')
        state['phase'] = 'observed_bracket';shared.write(path,state)
        bracket = shared.QUEUE/'jobs/small-sft62-all-device-RMS-observed-bracket-20261019-v1'
        if not bracket.exists():
            bracket = enqueue('all_device_RMS_observed_bracket_manifest_v1.json',
                [model/'receipt.json',model/'worker/result.json',cpu/'receipt.json',cpu/'worker/result.json'])
        terminal(bracket)
        decision = shared.OUTPUT/'one600_after_checkpoint_screen_decision_v1.json'
        if not shared.read(bracket/'worker/result.json')['passed']:
            # Only the documented completed two-update screen is inconclusive:
            # a single update2 state check has disproportionate timing weight.
            # Keep its failed performance result and every checkpoint/wait cost.
            admission = shared.read(decision)
            for key,file in (('model_result_sha256',model/'worker/result.json'),
                             ('observed_result_sha256',bracket/'worker/result.json')):
                if hashlib.sha256(file.read_bytes()).hexdigest() != admission[key]:
                    raise ValueError('Specific checkpoint-screen evidence changed')
            if not admission['admit_one_sustained600_only']:
                raise ValueError('No specific bounded600 decision for this failed short screen')
            state['original_two_update_performance_gate_passed'] = False
            state['checkpoint_screen_decision'] = str(decision)
            shared.write(path,state)
        state['phase'] = 'sustained600';shared.write(path,state)
        sustained = enqueue('all_device_RMS_sustained600_manifest_v1.json',
            [bracket/'receipt.json',bracket/'worker/result.json',decision])
        terminal(sustained)
        throughput = sustained/'worker/throughput-energy-readout.json'
        if not shared.read(throughput)['throughput_all_windows_over_62_pct']:
            raise ValueError('600 or one of its10minutes missed62; stop before expensive quality')
        validate_bindings(sustained/'worker')
        criteria_cpu = shared.QUEUE/'jobs/small-sft62-all-device-RMS-quality-criteria-CPU-20261019-v1'
        terminal(criteria_cpu)
        if not shared.read(criteria_cpu/'worker/result.json')['passed']:
            raise ValueError('Original quality controls CPU proof failed')
        state['phase'] = 'actual_FP32';shared.write(path,state)
        actual = enqueue('all_device_RMS_actual_FP32_manifest_v1.json',
            [sustained/'receipt.json',throughput,cpu/'receipt.json',cpu/'worker/result.json'])
        terminal(actual);validate_bindings(actual/'worker')
        source = replace_exact(inspect.getsource(qualification.verify_actual), [
            ("'actual_FP32_closed_v1.json'","'all_device_RMS_actual_FP32_closed_v1.json'")])
        scope = dict(qualification.verify_actual.__globals__)
        exec(compile(source,__file__+':original_FP32_reader','exec'),scope)
        scope['verify_actual'](actual)
        state['phase'] = 'matched17_quality_and_cost';shared.write(path,state)
        pair = enqueue('all_device_RMS_matched17_manifest_v1.json',
            [sustained/'receipt.json',throughput,actual/'receipt.json',
             shared.OUTPUT/'all_device_RMS_actual_FP32_closed_v1.json',
             criteria_cpu/'receipt.json',criteria_cpu/'worker/result.json'])
        terminal(pair)
        if not shared.read(pair/'worker/result.json')['passed']:
            raise ValueError('Original two-seed heldout quality failed; do not promote')
        for seed in (7,11):
            validate_bindings(pair/f'worker/native-seed{seed}',expected=0)
            validate_bindings(pair/f'worker/current-seed{seed}')
        state.update(phase='throughput_and_pilot_quality_passed_missing_counters',
            sustained_readout=str(throughput),wholejob_costs=str(pair/'worker/result.json'),
            missing_evidence=['Same-window hardware DRAM/PCIe byte-counter permission/measurement'],
            finished_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path,state)
    except BaseException as error:
        state.update(phase='stopped',error=repr(error),stopped_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path,state)
        raise
