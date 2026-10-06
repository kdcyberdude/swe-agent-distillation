"""Preserve failed namespace1; use the unchanged complete-cycle controller for2."""
from types import FunctionType
import run_ROOT_CURRENT_assigned_six_preparation_cycle_v1 as previous

globals().update({name: value for name, value in vars(previous).items() if not name.startswith('__')})
UPDATE = 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP2'
FRESH = 'RESUMNATIVEK6RESTOREV6CURRENTASSIGNEDSIXPREP2'
replacements = {
    'reports/ROOT_actual_CURRENT_assigned_six_parent_launch_execution_v1.json': 'reports/ROOT_actual_CURRENT_assigned_six_parent_launch_execution_v2.json',
    'reports/ROOT_actual_native_CURRENT_assigned_six_preparation_closed_inputs_v1.json': 'reports/ROOT_actual_native_CURRENT_assigned_six_preparation_closed_inputs_v2.json',
    'reports/ROOT_actual_native_CURRENT_assigned_six_preparation_verification_execution_v1.json': 'reports/ROOT_actual_native_CURRENT_assigned_six_preparation_verification_execution_v2.json'}
for name, value in vars(previous).items():
    if isinstance(value, FunctionType) and value.__globals__ is vars(previous):
        code = value.__code__.replace(co_consts=tuple(replacements.get(item, item)
            if isinstance(item, str) else item for item in value.__code__.co_consts))
        globals()[name] = FunctionType(code, globals(), value.__name__, value.__defaults__, value.__closure__)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--control', type=Path); parser.add_argument('--control-sha')
    args = parser.parse_args()
    if args.execute:
        common.require(args.control is not None and args.control_sha, 'Exact ROOT control required')
        execute(args.control, args.control_sha)
    else:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'GPU_actions': 0, 'service_actions': 0}))
