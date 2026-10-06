"""One full/midpoint trace with an explicitly scoped BF16 reduction control."""
import json
from types import FunctionType, ModuleType
import torch
import natural17_operation_trace_world3_v1 as previous

IDENT = 'NATURAL17OPERATIONTRACEWORLD3PRECISIONV2'
UNIT = 'grpo-lab-natural17operationtraceworld3precisionv2.service'
O = previous.previous.prior.R / 'grpo_workstation_lab/experiments' / IDENT
scope = ModuleType('world3_precision_controls')
scope.__dict__.update(previous.scope.__dict__)
scope.gate = FunctionType(previous.scope.gate.__code__, scope.__dict__)

def atomic_new_json(path, payload):
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
    payload = {**payload, 'policy_arithmetic_changed': True,
               'allow_bf16_reduced_precision_reduction': False,
               'policy_numerical_qualified': False}
    if path.name.endswith('_result.json'):
        scores = payload['native_action_scores']
        actor = payload['actor_full_scores']
        delta = [abs(left-right) for left, right in zip(scores['full'], actor)]
        shared = [abs(left-right) for left, right in zip(scores['full'][:92], scores['midpoint'])]
        payload['measured_actor_parity'] = {'mean_abs': sum(delta)/len(delta), 'max_abs': max(delta),
            'passes_unchanged_thresholds': sum(delta)/len(delta) <= .02 and max(delta) <= .1}
        payload['full_midpoint_shared_action_difference'] = {
            'mean_abs': sum(shared)/len(shared), 'max_abs': max(shared), 'exact_equal': max(shared) == 0}
    previous.previous.atomic_new_json(path, payload)

paired_run = FunctionType(previous.previous.run.__code__, {
    **previous.previous.__dict__, 'prior': scope, 'IDENT': IDENT, 'UNIT': UNIT,
    'O': O, 'atomic_new_json': atomic_new_json})

def run():
    manifest = json.loads((O / 'manifest.json').read_text())
    assert manifest['precision_intervention'] == {
        'allow_bf16_reduced_precision_reduction': False, 'required_initial_readback': True,
        'restore_initial_value': True}
    initial = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    assert initial is True
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        paired_run()
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = initial
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is initial

if __name__ == '__main__':
    run()
