"""Current layout installation around the unchanged original SFT PM rank markers."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
SHARED = HERE / 'sft31_gpu_input_layout_sft_entry_v1.py'
SHARED_SHA = '982dfb3aa410fcf40e53fab83b5f4c51f97008800554557be74a9e724128c3c5'
MARKERS = HERE / 'pm_sft_pcie_rank_v1.py'
MARKERS_SHA = '495586cc00fd43f48760ecde67c355d3ef370e3c20b82388d4a01c7721328d90'
PLAN = HERE / 'sft31-gpu-input-layout-PM-v1-plan.json'


def load(path, digest, name):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Frozen original runtime changed: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    shared = load(SHARED, SHARED_SHA, '_layout_pm_original_entry_v1')
    shared.PLAN = PLAN
    plan = shared.preflight()
    arguments = sys.argv[sys.argv.index('--') + 1:]
    output = Path(arguments[arguments.index('--output') + 1])
    shared.require(arguments == shared.sft_argv(output)[1:], 'Exact original one-update prefix argv')
    shared.require(plan['PM_schema'] == 'sft31_gpu_input_layout_PM_v1'
        and plan['diagnostic_timing'] and plan['sampling']['physical_gpu'] == 2,
        'Current-layout selected-GPU2 diagnostic identity')
    shared.require(shared.NAME not in sys.modules and 'sft' not in sys.modules, 'Fresh canonical native/SFT modules')
    shared.write(output / ('gpu-layout-PM-rank' + os.environ['LOCAL_RANK'] + '.json'),
        {'schema': 'sft31_gpu_input_layout_PM_rank_binding_v1', 'rank': int(os.environ['LOCAL_RANK']),
         'rank_bridge_sha256': shared.sha(__file__), 'shared_entry_sha256': SHARED_SHA,
         'original_marker_sha256': MARKERS_SHA, 'plan_sha256': shared.sha(PLAN),
         'actual_original_SFT_argv': shared.sft_argv(output), 'diagnostic_timing': True})
    sys.path[:0] = [str(shared.PERF), str(shared.ADAPTERS)]
    native = types.ModuleType(shared.NAME)
    native.__file__ = str(shared.NATIVE)
    sys.modules[shared.NAME] = native
    exec(compile(shared.NATIVE.read_text(), str(shared.NATIVE), 'exec'), native.__dict__)
    state = shared.configure(native, 'gpu', output, plan)
    # The marker module still loads actual sft.py and observes its original
    # BoardEnergy call sites/code object. No replacement SFT function is used.
    markers = load(MARKERS, MARKERS_SHA, '_layout_pm_original_rank_markers_v1')
    markers.main()
    import torch.distributed as dist
    shared.require(not dist.is_initialized(), 'Original SFT NCCL group must be destroyed')
    shared.finish(native, state, 'gpu', output)


if __name__ == '__main__':
    main()
