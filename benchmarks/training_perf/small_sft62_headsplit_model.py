"""All-six RMS/R12288 with the independently screened heterogeneous primals."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import small_sft62_frost_model as original
from small_sft62_sustained_worker import replace_exact

parent = original.parent


def rewrite(source):
    return replace_exact(original.rewrite(source), [
        ("'../small_sft62_frost_binding.py'", "'../small_sft62_headsplit_binding.py'")])


def source():
    return original.source()


if __name__ == '__main__':
    output = Path(sys.argv[sys.argv.index('--output')+1])
    cache = output.parent/'cache'
    if not cache.resolve().is_relative_to('/alex/gemma_swe_artifacts'):
        raise ValueError('Compiler caches must stay on Alex')
    os.environ.update(CUDNN_FRONTEND_COMPILED_CACHE=str(cache/'cudnn_frontend'),
        CUDNN_FRONTEND_COMPILED_CACHE_MAX_BYTES=str(256*2**20),
        XDG_CACHE_HOME=str(cache/'xdg'), CUTE_DSL_CACHE_DIR=str(cache/'cute_dsl'))
    exec(compile(source(), __file__+':model', 'exec'),
         {**globals(), 'parent':SimpleNamespace(rewrite=rewrite)})
