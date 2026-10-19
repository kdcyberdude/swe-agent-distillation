"""One bounded no-retry CPU→component→actual operands→seven-update bracket chain."""
from datetime import datetime, timezone
import os
import time

import small_sft62_continue_once as shared
import small_sft62_qualify_once as qualification


if __name__ == '__main__':
    deadline = time.monotonic()+10800
    path = shared.OUTPUT/'residual_stage_once_v1.json'
    state = dict(pid=os.getpid(), phase='waiting_CPU',
        started_utc=datetime.now(timezone.utc).isoformat(), strict_milestone_qualified=False,
        purpose='Rebuild deleted prepared residual/RMS evidence once; stop on first failed gate')
    shared.write(path, state)
    try:
        cpu = shared.QUEUE/'jobs/small-sft62-residual-rms-CPU-20261019-v1'
        receipt = shared.wait_receipt(cpu, deadline)
        if receipt.get('exit_code') != 0 or not shared.read(cpu/'worker/result.json')['passed']:
            raise ValueError('Fresh CPU proofs failed; no GPU job admitted')
        state.update(phase='component', CPU_passed=True)
        shared.write(path, state)
        component = qualification.enqueue('residual_component_manifest_v1.json',
            [cpu/'receipt.json', cpu/'worker/result.json', cpu/'worker/pytest.xml'])
        receipt = shared.wait_receipt(component, deadline)
        result = shared.read(component/'worker/result.json') if receipt.get('exit_code') == 0 else {}
        if not result.get('passed') or 2 not in result.get('eligible_devices', []):
            raise ValueError('SM89 original operation accuracy/materiality gate failed')
        state.update(phase='actual_native_operands', component_passed=True)
        shared.write(path, state)
        actual = qualification.enqueue('residual_actual_manifest_v1.json',
            [component/'receipt.json', component/'worker/result.json'])
        receipt = shared.wait_receipt(actual, deadline)
        if receipt.get('exit_code') != 0 or not shared.read(actual/'worker/result.json')['passed']:
            raise ValueError('Actual native-input/original FP64 gate failed')
        state.update(phase='full_model_bracket', actual_FP64_passed=True)
        shared.write(path, state)
        model = qualification.enqueue('residual_model_manifest_v1.json',
            [actual/'receipt.json', actual/'worker/result.json',
             actual/'worker/model/residual-rms-actual-result.json'])
        receipt = shared.wait_receipt(model, deadline)
        result = shared.read(model/'worker/qualified-screen.json') if receipt.get('exit_code') == 0 else {}
        if not result.get('passed'):
            raise ValueError('Original fullmodel numerical/materiality/drift gate failed')
        state.update(phase='model_screen_passed_needs_observed_bracket',
            original_adapter_gradient_caps_passed=True, model_cost_gate_passed=True,
            finished_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path, state)
    except BaseException as error:
        state.update(phase='stopped', error=repr(error), stopped_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path, state)
        raise
