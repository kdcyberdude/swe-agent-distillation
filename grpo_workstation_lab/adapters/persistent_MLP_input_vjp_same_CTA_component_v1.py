"""Held actual1/1024/575 B/same-CTA/B component; no model or optimizer step."""
import argparse
from types import FunctionType

import persistent_MLP_input_vjp_component_v1 as previous
import persistent_MLP_input_vjp_megakernel_v5 as backend

ROOT, LAB, shared = previous.ROOT, previous.LAB, previous.shared
Path, ownership, time = previous.Path, previous.ownership, previous.time
IDENT = 'PERSISTENTMLPVJPSAMECTACOMPONENT5090V1'
UNIT = 'grpo-lab-persistentmlpvjpsamectacomponent5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/persistent_MLP_input_vjp_same_CTA_component_v1.json'
ORDER, CASES = previous.ORDER, previous.CASES
CONTRACT = {**previous.CONTRACT, 'cross_CTA_dependency_polling': False,
    'independent_gate_up_operands': True, 'candidate_tile': [32, 64, 64],
    'sm120_M1_offline_stack_bytes': 8, 'sm120_M1024_M575_offline_stack_bytes': 0,
    'input_scope': previous.CONTRACT['input_scope'] + ' New same-CTA fullK twin producers, separate BF16 rounds and inline BF16 ADD; no old actual byte/speed qualification inherited.'}
_code = previous.preflight.__code__.replace(co_consts=tuple(value.replace('29812', '29817')
    if isinstance(value, str) else 29817 if value == 29812 else value for value in previous.preflight.__code__.co_consts))
preflight = FunctionType(_code, {**previous.preflight.__globals__, **globals()})
execution_gate = FunctionType(previous.execution_gate.__code__, {**previous.execution_gate.__globals__, **globals()})
memory_snapshot = FunctionType(previous.memory_snapshot.__code__, {**previous.memory_snapshot.__globals__, 'OUT': OUT})
output_checks, require_cuda_peak = previous.output_checks, previous.require_cuda_peak
measured = FunctionType(previous.measured.__code__, {**previous.measured.__globals__, **globals()})
run_component = FunctionType(previous.run_component.__code__, {**previous.run_component.__globals__, **globals()})
run = FunctionType(previous.run.__code__, {**previous.run.__globals__, '_run': run_component})

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); run(parser.parse_args().manifest)
