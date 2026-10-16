"""Slower polling retains exact native instrumentation and enlarged event limits."""
from pathlib import Path
import pytest
from benchmarks.training_perf.test_small_sft_layer_observer import load


def test_actual_constructor_policy_uses_two_ms_without_weakening_capacity():
    module=load('small_sft_util50_projection_observer_2ms.py')
    policy=module.query.Observer.__init__.__globals__['POLICY']
    assert policy['interval_seconds']==.002 and policy['maximum_events']==65536 and policy['maximum_active_events']==64
    assert module.query.core.CompletionObserver._poll.__name__=='poll_pending'


@pytest.mark.parametrize('screen',[None,2])
def test_two_ms_controller_native_loop_source_inverse(screen):
    controller=load('small_sft_util50_projection_2ms_controller.py');native=load('baseline32k-native-sft-loop-v1.py')
    assert callable(controller.base.bind_main(native.main,Path('/tmp/projection-2ms-controller'),0,
      ['GPU-'+str(i)for i in range(6)],snapshot_update17=screen is None,fine_observer=True,screen_updates=screen))
