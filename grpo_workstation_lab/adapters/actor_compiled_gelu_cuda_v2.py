"""Unchanged compiled GELU comparison under a fresh root diagnostic owner."""
from types import FunctionType
import actor_compiled_gelu_cuda_v1 as previous
IDENT = 'BF16ACTORCOMPILEDGELUGPU2'
UNIT = 'grpo-lab-bf16actorcompiledgelugpu2.service'
OUT = previous.ROOT / 'grpo_workstation_lab/experiments' / IDENT
gate = FunctionType(previous.gate.__code__, {**previous.gate.__globals__, 'IDENT': IDENT, 'UNIT': UNIT, 'O': OUT})
run = FunctionType(previous.run.__code__, {**previous.__dict__, 'IDENT': IDENT, 'UNIT': UNIT, 'OUT': OUT, 'gate': gate})
if __name__ == '__main__':
    run()
