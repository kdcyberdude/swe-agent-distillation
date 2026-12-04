"""CPU admission for exact observer composition and zero binary state exports."""
import inspect
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import small_sft62_sustained as controller
import small_sft62_sustained_worker as worker
import small_sft_run as runner
import training_state


@pytest.mark.parametrize('screen', (False, True))
def test_exact_current_recipe_and_sustained_observer(screen, tmp_path):
    changed = worker.recipe_source((HERE/'small_sft_forward_cache_run.py').read_text())
    compile(changed, 'recipe', 'exec')
    assert 'small_sft_compressed_mlp_scratch_binding' in changed
    assert '_install_sustained(source)' in changed
    bank = worker.install_sustained((HERE/'research/small_sft_util50_bank12_run.py').read_text())
    compile(bank, 'bank', 'exec')
    assert bank.count('_configure_sustained(runner)') == 1
    source = worker.runner_source(inspect.getsource(runner.main), screen=screen)
    compile(source, 'runner', 'exec')
    assert 'baseline32k-native-sft-loop-v1.py' in source
    assert 'signal.alarm(220)' in source if screen else 'signal.alarm(820)' in source
    observer = runner.load(HERE/'research/small_sft_util50_projection_2ms_controller.py', 'admission_observer')
    native = runner.load(HERE/'research/baseline32k-native-sft-loop-v1.py', 'admission_native')
    bound = observer.base.bind_main(native.main, tmp_path, 2, ['uuid']*6,
        snapshot_update17=not screen, fine_observer=True, screen_updates=2 if screen else None)
    assert callable(bound)
    readout = controller.reader_source(screen=screen)
    compile(readout, 'reader', 'exec')
    assert 'records_per_update=142' in readout if screen else 'records_per_update = 142' in readout
    assert 'counter_windows(' not in readout and 'capture.jsonl' not in readout
    if not screen:
        assert 'threshold_pct=62' in readout and 'complete_bytes = False' in readout
    assert not torch.cuda.is_initialized()


def test_changed_source_rejected():
    with pytest.raises(ValueError, match='Unique sustained'):
        worker.runner_source(inspect.getsource(runner.main).replace('output_budget = 2**30', 'output_budget = 7'), screen=True)


@pytest.mark.parametrize('model_name', ('rank2.training-state.safetensors',
    'adapters.full.safetensors', 'unexpected-model.safetensors'))
def test_binary_artifact_policy_keeps_gradients_and_rejects_models(tmp_path, model_name):
    for rank in range(6):
        (tmp_path/f'rank{rank}.gradients.safetensors').write_bytes(b'numerical evidence')
    assert controller.model_binary_paths(tmp_path) == []
    path = tmp_path/'update17'/model_name
    path.parent.mkdir()
    path.write_bytes(b'model export')
    assert controller.model_binary_paths(tmp_path) == [path]


def tensors():
    parameters = [torch.nn.Parameter(torch.tensor([i/100], dtype=torch.bfloat16)) for i in range(100)]
    names = [f'layer{i}.lora_A.weight' for i in range(100)]
    optimizer = SimpleNamespace(state={p:dict(step=torch.tensor(17.),
        exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p)) for p in parameters})
    return parameters, names, optimizer


@pytest.mark.parametrize('folder', ('update2', 'update17', 'final'))
def test_all400_hashes_without_binary_writes(folder, tmp_path):
    path = tmp_path/folder
    path.mkdir()
    parameters, names, optimizer = tensors()
    captured = {}
    originals = training_state.tensor_record, training_state.save_file, training_state.export_training_state
    with worker.evidence_only_exports(torch, training_state, captured) as skipped:
        result = training_state.export_training_state(parameters, names, optimizer, path, 2)
        assert len(result['tensors']) == 400 and all(len(v['sha256']) == 64 for v in result['tensors'].values())
        with pytest.raises(ValueError, match='does not export'):
            training_state.export_training_state(parameters, names, optimizer, path, 2, gather_adapters=True)
    assert (training_state.tensor_record, training_state.save_file, training_state.export_training_state) == originals
    assert len(skipped) == 1 and skipped[0]['tensors'] == 400
    assert not list(path.glob('*.safetensors'))
    assert len(captured) == (100 if folder == 'update17' else 0)
    if captured:
        assert all(torch.equal(captured[name], p) for name, p in zip(names, parameters))


def test_exception_restores_writer_and_rejects_nonfinite(tmp_path):
    originals = training_state.tensor_record, training_state.save_file, training_state.export_training_state
    parameters, names, optimizer = tensors()
    with torch.no_grad():
        parameters[0].fill_(float('nan'))
    with pytest.raises(RuntimeError, match='Nonfinite'):
        with worker.evidence_only_exports(torch, training_state, {}):
            training_state.export_training_state(parameters, names, optimizer, tmp_path, 2)
    assert (training_state.tensor_record, training_state.save_file, training_state.export_training_state) == originals
    assert not list(tmp_path.glob('*'))
