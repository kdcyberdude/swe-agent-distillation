"""Default-off forward-only SM120 scheduling pilot on selected Norm48 SFT."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e2b_compact_sft_resume_20261008 import load, sha


class ForwardOnly:
    def __init__(self, native, candidate, calls):
        self.native, self.candidate, self.calls = native, candidate, calls

    def forward_recompute(self, scores, mask):
        self.calls['forward_recompute'] += 1
        return self.candidate.forward_recompute(scores, mask)

    def __getattr__(self, name):
        return getattr(self.native, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--softmax-arm', choices=('native', 'forward_interleave'), required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0}')
        return
    plan = json.loads(args.plan.read_text())
    assert plan['dispatch_admitted'] is True and plan['norm_arm'] == 'fused'
    assert plan['softmax_arm'] == args.softmax_arm and plan['candidate_ranks'] == [0, 1, 5]
    for path, digest in plan['source_sha256'].items():
        assert sha(path) == digest, path
    qualified = json.loads(Path(plan['operation_readout']['path']).read_text())
    assert sha(plan['operation_readout']['path']) == plan['operation_readout']['sha256']
    assert qualified['status'] == 'ONE_RETAINED_SM120_ROW_SCHEDULING_DIAGNOSTIC_ADMITTED'
    assert all(v['full_BF16_bytes_exact'] and v['mismatched_raw_BF16_elements'] == 0 for v in qualified['numerical'].values())
    import torch
    import softmax_backward
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    capability = list(torch.cuda.get_device_capability(rank))
    assert capability == ([12, 0] if rank in plan['candidate_ranks'] else [8, 9])
    original = softmax_backward.extension
    calls, active, completed = Counter(), False, False
    native = original()
    assert sha(native.__file__) == plan['native_library']['sha256']
    try:
        if args.softmax_arm == 'forward_interleave' and rank in plan['candidate_ranks']:
            pin = plan['candidate_library']
            assert pin == qualified['candidate_library'] and sha(pin['path']) == pin['sha256']
            spec = importlib.util.spec_from_file_location('e2b_softmax_resource_head_interleave_resume_20261008', pin['path'])
            candidate = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(candidate)
            proxy = ForwardOnly(native, candidate, calls)
            softmax_backward.extension = lambda: proxy
            active = True
        norm = load(plan['norm_entry'], '_e2b_softmax_resource_selected_norm')
        sys.argv = [plan['norm_entry'], '--run', '--plan', str(args.plan), '--norm-arm', 'fused', '--output', str(args.output)]
        norm.main()
        completed = True
    finally:
        softmax_backward.extension = original
        args.output.mkdir(parents=True, exist_ok=True)
        witness = dict(schema='e2b_softmax_forward_schedule_SFT_runtime_v1', rank=rank,
            softmax_arm=args.softmax_arm, candidate_active=active, completed=completed,
            calls=dict(calls), capability=capability, plan_sha256=sha(args.plan), entry_sha256=sha(__file__),
            actual_native_library=dict(path=str(Path(native.__file__).resolve()), sha256=sha(native.__file__)),
            original_extension_restored=softmax_backward.extension is original,
            original_selected_norm_delegations=1, original_SFT_source_forks=0,
            backward_arithmetic_native=True, cached_forward_arithmetic_native=True,
            automatic_promotion=False)
        with (args.output / f'softmax-forward-runtime-rank{rank}.json').open('x') as f:
            json.dump(witness, f, indent=2, allow_nan=False)
            f.write('\n')


if __name__ == '__main__':
    main()
