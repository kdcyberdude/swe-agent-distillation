from pathlib import Path

import small_sft62_frost_R14_model as model
import small_sft62_frost_R14_bracket as bracket


def test_joint_worker_preserves_current_objective_and_independent_changes():
    text = Path(model.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    actual = model.rewrite(text)
    assert actual.replace("'../small_sft62_frost_binding.py'",
        "'../small_sft_compressed_mlp_scratch_binding.py'", 1) == model.quota.rewrite(text)
    assert "'../small_sft62_R14_cache.py'" in actual
    compile(actual, 'joint_recipe', 'exec')
    compile(model.original.source(), 'joint_worker', 'exec')
    text = bracket.source()
    compile(text, 'joint_bracket', 'exec')
    assert 'small_sft62_frost_R14_model.py' in text
    assert "assert peer['rows']==(14336 if fused else 12288)" in text
