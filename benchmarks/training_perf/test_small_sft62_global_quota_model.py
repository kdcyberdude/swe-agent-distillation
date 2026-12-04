from pathlib import Path

import small_sft62_global_quota_model as model
import small_sft62_global_quota_bracket as bracket


def test_exact_cache_and_primal_composition_in_complete_model():
    text = Path(model.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    inverse = model.rewrite(text).replace("'../small_sft62_global_quota_cache.py'",
        "'../small_sft_compressed_mlp_scratch_cache.py'",1).replace(
        "'../small_sft62_frost_binding.py'","'../small_sft_compressed_mlp_scratch_binding.py'",1)
    assert inverse==model.parent.rewrite(text)
    compile(model.original.source(),'global_quota_model','exec')
    compile(bracket.source(),'global_quota_bracket','exec')
