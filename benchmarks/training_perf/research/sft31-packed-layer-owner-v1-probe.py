"""Prepared-only wrapper of the unchanged original two-layer checkpoint probe."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PLAN = HERE / 'sft31-packed-layer-owner-v1-plan.json'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prepared():
    base = load('original_two_layer_checkpoint_probe', HERE / 'sft31_layer_owner_checkpoint_probe_v1.py')
    base.PLAN = PLAN
    base.__file__ = str(Path(__file__).resolve())  # Its unchanged controller launches this opt-in wrapper.
    return base


def rank_run(mode, output):
    base = prepared()
    draft = load('packed_layer_transport_draft_v1', HERE / 'sft31-packed-layer-owner-v1.draft.py')
    expected = base.read(PLAN)['represented_weight_sha256']
    original_subset = base.subset_owner
    holder = {}
    def subset(helper, policy, events):
        owner = original_subset(helper, policy, events)
        import sft31_w4_input_vjp_v1 as decode
        close = draft.install_transport(owner, events, base.BASE / 'model.safetensors', expected, decode.decode_weight)
        holder.update(owner=owner, close=close)
        return owner
    base.subset_owner = subset
    try:
        base.rank_run(mode, output)
    finally:
        if 'owner' in holder:
            owner = holder['owner']
            holder['close']()
            base.write(output / ('rank' + __import__('os').environ['LOCAL_RANK'] + '.packed-transport.json'),
                {'mode': mode, 'transport': owner.packed_transport,
                 'diagnostic_timing': True, 'scope': 'Actual layers4/5 compressed layer-entry storage transport only',
                 'training_quality': 'unmeasured', 'whole_training_dram_gb_s': None})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--_rank', choices=('control', 'candidate'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args._rank:
        sys.path.insert(0, str(HERE))
        rank_run(args._rank, args.output)
    elif args.run:
        prepared().controller(args.output)
    else:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'plan': str(PLAN)}))
