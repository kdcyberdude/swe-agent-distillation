"""Unchanged original-capture producer routed to learner V3 and verifier V2."""
from types import FunctionType

import prepare_native_current_head_values_v1 as _native_producer_source_v2

for name, value in _native_producer_source_v2.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

import resum_grpo_training_native_value_v3 as learner

prepare = FunctionType(_native_producer_source_v2.prepare.__code__, globals(), 'prepare')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provenance', type=Path, required=True)
    parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.provenance, args.binding)))
