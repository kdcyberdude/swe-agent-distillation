"""Same owned1/1024/575 B/persistent/B inputs; only grid4 frontend differs."""
import argparse
from types import FunctionType

import persistent_MLP_input_vjp_component_v1 as previous
import persistent_MLP_input_vjp_megakernel_v4 as backend

ROOT, LAB, shared = previous.ROOT, previous.LAB, previous.shared
Path, ownership = previous.Path, previous.ownership
time = previous.time
IDENT = 'PERSISTENTMLPVJPGRID4COMPONENT5090V1'
UNIT = 'grpo-lab-persistentmlpvjpgrid4component5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/persistent_MLP_input_vjp_grid4_component_v1.json'
ORDER, CASES = previous.ORDER, previous.CASES
CONTRACT = {**previous.CONTRACT, 'candidate_worker_cap_per_SM': 4,
    'resident_four_CTAs_per_SM_guaranteed': False,
    'input_scope': previous.CONTRACT['input_scope'] + ' Only min(4*SMcount,tiles) grid changes; original kernel/publication/poll limit/math remain unchanged.'}
_code = previous.preflight.__code__.replace(co_consts=tuple(value.replace('29812', '29816')
    if isinstance(value, str) else 29816 if value == 29812 else value for value in previous.preflight.__code__.co_consts))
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
