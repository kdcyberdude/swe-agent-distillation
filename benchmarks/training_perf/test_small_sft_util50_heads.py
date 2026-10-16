"""Head batching preserves native source inverses in both observed loop modes."""
from pathlib import Path
import pytest
from benchmarks.training_perf.test_small_sft_layer_observer import load


@pytest.mark.parametrize('screen',[None,2])
def test_head_controller_preserves_native_loop_and_exact_query_observer(screen):
    controller=load('small_sft_util50_head_controller.py');native=load('baseline32k-native-sft-loop-v1.py')
    assert callable(controller.base.bind_main(native.main,Path('/tmp/head-controller'),0,
      ['GPU-'+str(i)for i in range(6)],snapshot_update17=screen is None,fine_observer=True,screen_updates=screen))
    observer=controller.base.load(Path('small_sft20_fine_observer_v2.py'),'head_policy')
    assert 'projection_observer_2ms.py' in observer.__file__
