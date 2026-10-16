"""Row-count selection changes only the measured peer workload split."""
from types import SimpleNamespace
from pathlib import Path
import pytest
from benchmarks.training_perf.test_small_sft_util50_mlp import load


def test_row_selection_preserves_runtime_inputs_and_calls_real_bank(monkeypatch):
    module=load('small_sft_util50_bank12_binding.py');calls=[]
    monkeypatch.setattr(module,'original_load',lambda *args:SimpleNamespace(PeerMLP=lambda *args:calls.append(args)or args))
    selected=module.selected(SimpleNamespace(name='small_sft_util50_peer_bank.py'),'test')
    assert selected.PeerMLP('torch','dist',2,8192)==('torch','dist',2,12288)
    with pytest.raises(AssertionError):selected.PeerMLP('torch','dist',2,16384)
    assert len(calls)==1


@pytest.mark.parametrize('screen',[None,2])
def test_original_sustained_loop_and_measurement_source_inverse(screen):
    from benchmarks.training_perf.test_small_sft_layer_observer import load as observer_load
    controller=observer_load('small_sft_util50_bank12_controller.py')
    native=observer_load('baseline32k-native-sft-loop-v1.py')
    bound=controller.base.bind_main(native.main,Path('/tmp/bank12-cpu'),0,['GPU-'+str(i)for i in range(6)],
      snapshot_update17=screen is None,fine_observer=True,screen_updates=screen)
    assert callable(bound)
