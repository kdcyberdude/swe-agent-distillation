"""All-six RMS/FROST with extra MLP offload only at global-attention layers."""
from pathlib import Path
import sys
from types import SimpleNamespace

import small_sft62_frost_model as original
from small_sft62_frost_observed_worker import configure_cache
from small_sft62_sustained_worker import replace_exact

parent = original.parent


def rewrite(source):
    return replace_exact(original.rewrite(source), [
        ("'../small_sft_compressed_mlp_scratch_cache.py'","'../small_sft62_global_quota_cache.py'")])


if __name__ == '__main__':
    configure_cache(Path(sys.argv[sys.argv.index('--output')+1]))
    exec(compile(original.source(),__file__+':model','exec'),
         {**globals(),'parent':SimpleNamespace(rewrite=rewrite)})
