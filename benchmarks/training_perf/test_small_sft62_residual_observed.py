import ast
import inspect
from pathlib import Path

import small_sft62_residual_observed_worker as candidate
import small_sft62_sustained_worker as parent
import small_sft62_sustained as controller


def test_exact_observed_recipe_adds_only_prepared_binding():
    source = (Path(__file__).with_name('small_sft_forward_cache_run.py')).read_text()
    original = parent.recipe_source(source)
    changed = candidate.recipe_source(source)
    restored = changed.replace(
        '    import small_sft_residual_rms_binding as _residual_rms\n', '', 1).replace(
        "_residual_rms.binding(torch, gemma, rank=int(os.environ['LOCAL_RANK'])) as _residual_state, ", '', 1)
    assert restored == original
    assert '_configure_sustained(runner)' not in changed
    assert '_configure_sustained' in changed
    assert 'small_sft_compressed_mlp_scratch_cache.py' in changed
    assert 'Native thread' not in changed
    ast.parse(changed)


def test_original_controller_requires_one_worker_seam():
    source = inspect.getsource(controller.main)
    old = "str(HERE/'small_sft62_sustained_worker.py')"
    assert source.count(old) == 1
    changed = parent.replace_exact(source, [(old, "str(HERE/'small_sft62_residual_observed_worker.py')")])
    assert changed.replace('small_sft62_residual_observed_worker.py', 'small_sft62_sustained_worker.py') == source
