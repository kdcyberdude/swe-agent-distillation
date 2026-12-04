from pathlib import Path

import pytest

import small_sft62_gradient_batch_aux_worker as auxiliary
import small_sft62_gradient_batch_cold as cold


def test_auxiliary_recipe_restores_owners_on_failure_and_keeps_full_producer():
    original_source,original_binding = auxiliary.shared.recipe_source,auxiliary.rms.binding
    with pytest.raises(RuntimeError,match='deliberate CPU failure'):
        with auxiliary.activation():
            source = auxiliary.shared.recipe_source(Path(auxiliary.__file__).with_name('small_sft_forward_cache_run.py').read_text())
            assert '_configure_gradient_validation' in source
            compile(source,'cold_gradient_recipe','exec')
            compile(cold.train_source(),'cold_RAM_producer','exec')
            raise RuntimeError('deliberate CPU failure')
    assert auxiliary.shared.recipe_source is original_source
    assert auxiliary.rms.binding is original_binding
