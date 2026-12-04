"""Spend the faster SM120 primal's headroom on measured R14336 MLP service."""
from pathlib import Path
import sys
from types import SimpleNamespace

import small_sft62_frost_model as original
import small_sft62_R14_model as quota
from small_sft62_frost_observed_worker import configure_cache
from small_sft62_sustained_worker import replace_exact


def rewrite(source):
    return replace_exact(quota.rewrite(source), [
        ("'../small_sft_compressed_mlp_scratch_binding.py'", "'../small_sft62_frost_binding.py'")])


if __name__ == '__main__':
    configure_cache(Path(sys.argv[sys.argv.index('--output')+1]))
    exec(compile(original.source(), __file__+':model', 'exec'),
         {**globals(), 'parent':SimpleNamespace(rewrite=rewrite)})
