"""Current all-device RMS recipe with SM120-only vendor global forward."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import small_sft62_all_rms_model as original
import small_sft_compressed_mlp_scratch_model_run as parent
from small_sft62_sustained_worker import replace_exact


def rewrite(source):
    return replace_exact(parent.rewrite(source), [
        ("'../small_sft_compressed_mlp_scratch_binding.py'", "'../small_sft62_frost_binding.py'")])


def source():
    return replace_exact(original.source(), [
        ('import small_sft_compressed_mlp_scratch_model_run as parent',
         '# Selected parent supplied by the primal-only wrapper.')])


if __name__ == '__main__':
    output = Path(sys.argv[sys.argv.index('--output')+1])
    cache = output.parent/'cache'
    if not cache.resolve().is_relative_to('/alex/gemma_swe_artifacts'):
        raise ValueError('Vendor compiler caches must stay on Alex')
    os.environ.update(CUDNN_FRONTEND_COMPILED_CACHE=str(cache/'cudnn_frontend'),
        CUDNN_FRONTEND_COMPILED_CACHE_MAX_BYTES=str(256*2**20),
        XDG_CACHE_HOME=str(cache/'xdg'), CUTE_DSL_CACHE_DIR=str(cache/'cute_dsl'))
    exec(compile(source(), __file__+':model', 'exec'),
         {**globals(), 'parent':SimpleNamespace(rewrite=rewrite)})
