"""Fresh probe namespace; unchanged bounded receipt wait and original join."""
from types import FunctionType
import postupdate27_sync_probe_receipt_wait_v3 as prior

for name, value in prior.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

UNIT = 'grpo-lab-postupdatesyncprobe27receiptwaitv4.service'
EXPERIMENT_ID = 'POSTUPDATESYNCPROBE27RECEIPTWAITV4'
join = FunctionType(prior.join.__code__, globals(), 'join')
assert prior.run.__code__.co_consts.count('POSTUPDATESYNCPROBE27RECEIPTWAITV3') == 1
run = FunctionType(prior.run.__code__.replace(co_consts=tuple(
    EXPERIMENT_ID if value == 'POSTUPDATESYNCPROBE27RECEIPTWAITV3' else value
    for value in prior.run.__code__.co_consts)), globals(), 'run')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    FunctionType(_owner_gate.__code__, {**_owner_gate.__globals__, 'UNIT': UNIT})(args.manifest.resolve().parent)
    print(json.dumps(run(args.manifest.resolve())), flush=True)
