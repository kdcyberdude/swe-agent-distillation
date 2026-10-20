from pathlib import Path
import pytest
from benchmarks.training_perf import large_sft_GPU6_backend_window as window,large_sft_fresh_cache33_service_isolated_run as runner
from benchmarks.training_perf.restart_20261019_retained import large_sft50_prepare_cache33_sustained_seed7_v2 as prepare
from benchmarks.training_perf.restart_20261019_retained import large_sft50_prepare_cache33_sustained_seed7_v3 as recovery
from benchmarks.training_perf.restart_20261019_retained import large_sft50_prepare_cache33_sustained_seed7_v4 as complete


def test_window_rejects_enabled_or_changed_backend_identity():
    text='10:\n\ttype: comfyui_selfstart\n\tenabled: false\n\tsettings:\n\t\tGPU_ID: 6\n\t\tExtraArgs: --port 7006\n'
    assert window.backend(text)['backend_id']==10
    for value in (text.replace('enabled: false','enabled: true'),text.replace('GPU_ID: 6','GPU_ID: 5'),text.replace('7006','7005')):
        with pytest.raises(AssertionError):window.backend(value)


def test_actual_admission_guard_keeps_original_controller_and_all_worker_checks():
    assert runner.controlled.__code__ is runner.parent.controller.__code__
    assert runner.controlled.__globals__=={**runner.parent.controller.__globals__,'ENTRY':Path(runner.__file__).absolute()}
    assert runner.validate_plan is runner.parent.validate_plan and runner.worker is runner.parent.worker
    assert runner.main.__globals__['controller'] is runner.controller
    text=prepare.source();compile(text,'prepared_common600_v2','exec')
    assert 'window.check()' in text and 'large_sft_fresh_cache33_service_isolated_run as worker' in text
    assert 'worker.parent.parent.' not in text
    assert 'cache33_sustained_seed7_readout_v2.json' in text and 'cache33_collector_CPU_isolation_v2.json' in text
    assert 'cache33_sustained_seed7_GPU_completion_v2.json' in text and 'cache33_sustained_seed7_GPU_completion_v1.json' not in text


def test_reboot_recovery_preserves_counter_readiness_and_versions_only_own_outputs():
    text=recovery.source();compile(text,'recovered_common600_v3','exec')
    assert 'counter_CPU_readiness_v2.json' in text and 'counter_CPU_readiness_v3.json' not in text
    assert 'cache33_sustained_seed7_GPU_completion_v3.json' in text and 'cache33_service_window_v3.json' in text
    assert 'cache33_sustained_seed7_readout_v3.json' in text and '20261020-v2' not in text


def test_recovery_has_external_source_bindings_before_any_generated_code_runs():
    assert complete.window is prepare.window and complete.legacy==prepare.legacy
    text=complete.source();compile(text,'common600_explicit_bindings_v4','exec')
    assert 'counter_CPU_readiness_v2.json' in text and 'cache33_service_window_v4.json' in text
    assert 'cache33_sustained_seed7_GPU_completion_v4.json' in text and '20261020-v3' not in text
