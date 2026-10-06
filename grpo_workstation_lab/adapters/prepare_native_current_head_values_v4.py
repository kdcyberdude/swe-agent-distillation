"""Original HTTP producer for explicit PP1/PP3 native policy learner V5."""
from types import FunctionType

import prepare_native_current_head_values_v3 as frozen
for name, value in frozen.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
import resum_grpo_training_native_value_v5 as learner
prepare = FunctionType(frozen.prepare.__code__, globals(), 'prepare', frozen.prepare.__defaults__, frozen.prepare.__closure__)
prepare.__kwdefaults__ = frozen.prepare.__kwdefaults__

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provenance', type=Path, required=True)
    parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.provenance, args.binding)))
