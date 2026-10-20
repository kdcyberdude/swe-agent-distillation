"""Join every actual provider to the current control's complete VJP source."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/small-sft62-FROST-seven-update-model-20261020-v1/worker/before'


def providers(output, updates):
    proofs = []
    for rank in range(6):
        read = lambda path:json.loads(path.read_text())
        expected = read(CONTROL/f'rank{rank}.compressed-attention.json')['provider']
        actual = read(Path(output)/f'rank{rank}.compressed-attention.json')['provider']
        keys = ('VJP_source_sha256', 'score_source_sha256', 'group_heads', 'pack_depth', 'compressible_memory')
        state = actual['FROST_primal']
        enabled = rank in (0, 1, 5)
        if (any(actual[key] != expected[key] for key in keys)
                or state['enabled'] != enabled or state['calls'] != (7*(updates+1) if enabled else 0)):
            raise ValueError('Actual full native VJP/source and exact cached primal call counts required')
        proofs.append(actual)
    return proofs
