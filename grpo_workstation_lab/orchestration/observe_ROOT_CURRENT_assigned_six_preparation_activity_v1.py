"""Reuse the read-only six-card observer for the new exact update owner."""
import argparse
from types import FunctionType
import observe_ROOT_CURRENT_connections_outer_MLP_activity_v1 as previous

globals().update({name: value for name, value in vars(previous).items() if not name.startswith('__')})
ARTIFACT = common.L / 'experiments/RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP1'
UNIT = 'grpo-lab-resumnativek6updatecurrentassignedsixprep1.service'
observe = FunctionType(previous.observe.__code__, globals(), previous.observe.__name__,
                       previous.observe.__defaults__, previous.observe.__closure__)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    if parser.parse_args().execute:
        observe()
    else:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'CUDA_contexts_created': 0, 'service_actions': 0}))
