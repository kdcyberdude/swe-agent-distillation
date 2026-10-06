"""Independent three4090 trace using factory8 and pageable FSDP parameter offload."""

import hashlib
import json
from types import FunctionType, ModuleType

import natural17_operation_trace_v1 as previous
import qat_bf16_world3_offload_policy_v1 as loader
import qat_load_probe as identities

IDENT = 'NATURAL17OPERATIONTRACEWORLD3V1'
UNIT = 'grpo-lab-natural17operationtraceworld3v1.service'
O = previous.prior.R / 'grpo_workstation_lab/experiments' / IDENT
EXPECTED_GPUS = identities.EXPECTED_GPUS[2:5]

assert_rank_gpu_identity = FunctionType(identities.assert_rank_gpu_identity.__code__,
    {**identities.__dict__, 'EXPECTED_GPUS': EXPECTED_GPUS})
verify_rank_gpu = FunctionType(identities.verify_rank_gpu.__code__,
    {**identities.__dict__, 'EXPECTED_GPUS': EXPECTED_GPUS,
     'assert_rank_gpu_identity': assert_rank_gpu_identity})

# Reuse the original owner/caps/source/capture gate and paired operation trace.
# Bindings are private to this entry; imported module globals are not modified.
scope = ModuleType('world3_operation_trace_controls')
scope.__dict__.update(previous.prior.__dict__)
scope.factory = loader
scope.require_lease = loader.require_loader_scope
scope.verify_rank_gpu = verify_rank_gpu
scope.gate = FunctionType(previous.prior.gate.__code__, scope.__dict__)


def atomic_new_json(path, payload):
    if path.name.endswith('_result.json'):
        reference_path = previous.prior.R / 'grpo_workstation_lab/experiments/NATURAL17HIDDENCROSSOVER2' / f"rank_{payload['rank']+2}_result.json"
        manifest = json.loads((O/'manifest.json').read_text())
        relative = str(reference_path.relative_to(previous.prior.R))
        digest = hashlib.sha256(reference_path.read_bytes()).hexdigest()
        if manifest['source_sha256'].get(relative) != digest:
            raise RuntimeError('Unchanged six-rank forward reference is not source-pinned')
        reference = json.loads(reference_path.read_text())
        errors = {}
        for label in ('full', 'midpoint'):
            actual = payload['native_action_scores'][label]
            expected = reference['full_action_scores'][label]
            if len(actual) != len(expected):
                raise RuntimeError('Forward reference action count differs')
            delta = [abs(left-right) for left, right in zip(actual, expected)]
            errors[label] = {'max_abs': max(delta), 'mean_abs': sum(delta)/len(delta),
                             'exact_equal': actual == expected}
        payload = {**payload, 'six_rank_forward_reference_path': relative,
                   'six_rank_forward_reference_sha256': digest,
                   'offload_forward_reference_errors': errors}
    previous.atomic_new_json(path, payload)


run = FunctionType(previous.run.__code__,
    {**previous.__dict__, 'prior': scope, 'IDENT': IDENT, 'UNIT': UNIT, 'O': O,
     'atomic_new_json': atomic_new_json})


if __name__ == '__main__':
    run()
