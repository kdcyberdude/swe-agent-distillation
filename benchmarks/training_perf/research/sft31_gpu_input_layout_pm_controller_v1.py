"""Default-off current-layout binding to the unchanged five-counter PM controller."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CONTROLLER = HERE / 'pm_sft_pcie_controller_v1.py'
CONTROLLER_SHA = '9976f0b448ae23036373cfe9dbacd1d6f136f515333cd42bdc9b9d724ef792dc'
RANK = HERE / 'sft31_gpu_input_layout_pm_rank_v1.py'
PLAN = HERE / 'sft31-gpu-input-layout-PM-v1-plan.json'


def namespace():
    plan = json.loads(PLAN.read_text())
    if plan['PM_schema'] != 'sft31_gpu_input_layout_PM_v1' or not plan['diagnostic_timing']:
        raise ValueError('Current-layout diagnostic plan required')
    for name, digest in plan['source_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError('Sealed layout/PM source changed: ' + name)
    if hashlib.sha256(CONTROLLER.read_bytes()).hexdigest() != CONTROLLER_SHA:
        raise ValueError('Original PM controller changed')
    spec = importlib.util.spec_from_file_location('_layout_original_PM_controller_v1', CONTROLLER)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    original_write = base.write

    def write(path, value):
        if path.name == 'receipt.json' and path.parent.name == 'pm':
            value['input_layout_binding'] = {'schema': 'sft31_gpu_input_layout_PM_controller_binding_v1',
                'outer_controller_sha256': base.sha(__file__), 'original_controller_sha256': CONTROLLER_SHA,
                'rank_bridge_sha256': base.sha(RANK), 'plan_sha256': base.sha(PLAN),
                'original_worker_sha256': plan['source_sha256'][str(base.WORKER)],
                'layout_handler_sha256': plan['source_sha256'][str(HERE / 'sft31_gpu_input_layout_v1.py')],
                'diagnostic_timing': True}
        original_write(path, value)

    # Only the rank entry selection and appended diagnostic identity change.
    # Controller admission, inherited leases, owners, sampling, caps and cleanup
    # execute the original code against the original SFT and collector binary.
    base.RANK_WRAPPER = RANK
    base.write = write
    return base


def main():
    base = namespace()
    plan = json.loads(PLAN.read_text())
    arguments = sys.argv[1:]
    if arguments.count('--output') != 1:
        raise ValueError('One fresh output directory is required')
    output = arguments[arguments.index('--output') + 1]
    expected = [v.replace('{output}', output) for v in plan['controller_argv'][1:]]
    # Omit --run for the original CPU-only prepared plan, with every bound and
    # training argument still identical to the admitted runtime recipe.
    if '--run' not in arguments:
        expected.remove('--run')
    if arguments != expected:
        raise ValueError('Only the sealed selected-GPU2 counter recipe is admitted')
    base.main()


if __name__ == '__main__':
    main()
