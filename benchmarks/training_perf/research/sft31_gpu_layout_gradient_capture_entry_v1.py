"""Default-off thin current batch0 capture over frozen common original SFT entry."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE / 'sft31_gpu_input_layout_sft_entry_v1.py'
OBSERVER = HERE / 'sft31_gpu_layout_gradient_capture_v1.py'
PLAN = HERE / 'sft31-gpu-layout-current-batch0-capture-v1-plan.json'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--layout', choices=('cpu', 'gpu'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'source_prepared_only', 'GPU_calls': 0, 'plan': str(PLAN)}))
        return
    base = load(SHARED, '_frozen_common_SFT_capture_entry')
    base.PLAN = PLAN
    plan = base.preflight()  # Original source/fixture/stat/header/UUID gate before Torch.
    base.require(plan['diagnostic_extension']['schema'] == 'sft31_gpu_layout_current_batch0_capture_plan_v1', 'Unexpected capture plan')
    base.require(Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        == plan['diagnostic_extension']['required_boot_id'], 'Capture must use the newly bound common boot')
    base.require(plan['source_sha256'][str(Path(__file__).resolve())] == base.sha(__file__)
        and plan['source_sha256'][str(OBSERVER)] == base.sha(OBSERVER), 'Unadmitted observer source')
    original_configure = base.configure
    state = {}
    def configure(native, mode, output, provenance):
        result = original_configure(native, mode, output, provenance)
        import qat_bf16_recomputed_policy_v25 as factory
        original_init = factory.init_policy
        observer = load(OBSERVER, '_read_only_current_gradient_capture')
        capture = observer.Capture(int(os.environ['LOCAL_RANK']), mode, output, provenance)
        def initialize(*args, **kwargs):
            answer = original_init(*args, **kwargs)
            capture.install(answer[0], native)
            return answer
        factory.init_policy = initialize
        state.update(capture=capture, factory=factory, original_init=original_init)
        return result
    base.configure = configure
    import sys
    sys.argv = [str(SHARED), '--layout', args.layout, '--output', str(args.output)]
    try:
        base.main()  # Original main, schedule/math/optimizer/implicit exports/full clear.
        state['capture'].finish()
    finally:
        if state:
            state['factory'].init_policy = state['original_init']


if __name__ == '__main__':
    main()
