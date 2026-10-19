"""One bounded no-retry continuation from the queued RMS model gate to qualification."""
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import subprocess
import time

import small_sft62_continue_once as shared
import small_sft62_qualify_once as qualification
from small_sft62_sustained_worker import replace_exact


def status(name):
    command = [str(shared.ROOT/'benchmarks/.venv/bin/python'), str(shared.HELPERS/'gpu_queue.py'), 'status']
    result = json.loads(subprocess.check_output(command))
    shared.write(shared.OUTPUT/('residual_'+name+'_queue.json'), result)
    return result


def validate_bindings(output, *, expected=1):
    for rank in range(6):
        proof = shared.read(output/f'rank{rank}.residual-rms.json')
        if not proof['owner_restored'] or len(proof['bindings']) != expected:
            raise ValueError('Actual restored RMS binding required')
        for binding in proof['bindings']:
            if not binding['restored'] or binding['enabled'] != (rank in (2,3,4)):
                raise ValueError('Source-only original RMS selection required')
            if binding['enabled'] and (binding['root_pre_attention_fused']
                    or set(binding['pre']) != {'attention','MLP'}
                    or set(binding['post']) != {'attention','MLP','PLE'}):
                raise ValueError('Root fanout and all original RMS branches required')


if __name__ == '__main__':
    deadline = time.monotonic()+14400
    path = shared.OUTPUT/'residual_finish_once_v1.json'
    state = dict(pid=os.getpid(), phase='waiting_model_gate', strict_milestone_qualified=False,
        started_utc=datetime.now(timezone.utc).isoformat(),
        purpose='One no-retry gated observer bracket,600, fresh actualFP32 and two-seed RAM-only quality/cold-cost continuation')
    shared.write(path, state)
    def terminal(directory):
        receipt = shared.wait_receipt(directory, deadline)
        status(directory.name+'_completion')
        if receipt.get('exit_code') != 0:
            raise ValueError('Prerequisite job failed: '+directory.name)
        return receipt
    def enqueue(name, evidence):
        if status(name+'_admission').get('paused'):
            raise ValueError('New intentional queue pause; do not resume implicitly')
        return qualification.enqueue(name, evidence)
    try:
        model = shared.QUEUE/'jobs/small-sft62-residual-rms-gated-model-20261019-v1'
        terminal(model)
        if not shared.read(model/'worker/result.json')['passed']:
            raise ValueError('Original residual model gate failed')
        cpu = shared.QUEUE/'jobs/small-sft62-residual-observed-CPU-20261019-v1'
        terminal(cpu)
        if not shared.read(cpu/'worker/result.json')['passed']:
            raise ValueError('Observed recipe CPU gate failed')
        state.update(phase='observed_bracket', original_model_gate_passed=True)
        shared.write(path, state)
        bracket = enqueue('residual_observed_bracket_manifest_v1.json',
            [model/'receipt.json', model/'worker/result.json', model/'worker/model/qualified-screen.json',
             cpu/'receipt.json', cpu/'worker/result.json'])
        terminal(bracket)
        if not shared.read(bracket/'worker/result.json')['passed']:
            raise ValueError('Observed fullmodel cost/materiality/drift gate failed')
        state.update(phase='sustained600', observed_cost_gate_passed=True)
        shared.write(path, state)
        sustained = enqueue('residual_sustained600_manifest_v1.json',
            [bracket/'receipt.json', bracket/'worker/result.json'])
        terminal(sustained)
        throughput = sustained/'worker/throughput-energy-readout.json'
        if not shared.read(throughput)['throughput_all_windows_over_62_pct']:
            raise ValueError('600 or a minute missed62; no expensive quality job admitted')
        validate_bindings(sustained/'worker')
        auxiliary = shared.QUEUE/'jobs/small-sft62-residual-aux-CPU-20261019-v1'
        terminal(auxiliary)
        if not shared.read(auxiliary/'worker/result.json')['passed']:
            raise ValueError('Verification/quality producer CPU gate failed')
        state.update(phase='fresh_actual_FP32', throughput_all10_minutes_over62=True)
        shared.write(path, state)
        actual = enqueue('residual_actual_FP32_manifest_v1.json',
            [sustained/'receipt.json', throughput, auxiliary/'receipt.json', auxiliary/'worker/result.json'])
        terminal(actual)
        validate_bindings(actual/'worker')
        source = replace_exact(inspect.getsource(qualification.verify_actual), [
            ("'actual_FP32_closed_v1.json'", "'residual_actual_FP32_closed_v1.json'"),
        ])
        scope = dict(qualification.verify_actual.__globals__)
        exec(compile(source, __file__+':original_FP32_reader', 'exec'), scope)
        scope['verify_actual'](actual)
        state.update(phase='matched17_quality', original_actual_FP32_passed=True)
        shared.write(path, state)
        pair = enqueue('residual_matched17_manifest_v1.json',
            [sustained/'receipt.json', throughput, actual/'receipt.json',
             shared.OUTPUT/'residual_actual_FP32_closed_v1.json',
             auxiliary/'receipt.json', auxiliary/'worker/result.json'])
        terminal(pair)
        if not shared.read(pair/'worker/result.json')['passed']:
            raise ValueError('Original matched17 two-seed quality/norm gate failed')
        for seed in (7,11):
            validate_bindings(pair/f'worker/native-seed{seed}', expected=0)
            validate_bindings(pair/f'worker/current-seed{seed}')
        state.update(phase='throughput_and_pilot_quality_passed_missing_counters',
            matched17_two_seed_quality_passed=True, wholejob_costs=str(pair/'worker/result.json'),
            sustained_readout=str(throughput),
            missing_evidence=['Same-window hardware DRAM/PCIe byte-counter permission/measurement'],
            finished_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path, state)
    except BaseException as error:
        state.update(phase='stopped', error=repr(error), stopped_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path, state)
        raise
