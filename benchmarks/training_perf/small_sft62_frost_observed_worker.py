"""Original142-bracket all-RMS observer with only the SM120 primal provider."""
import os
from pathlib import Path

import small_sft62_residual_observed_worker as original

text = Path(original.__file__).read_text()
if text.count('small_sft_residual_rms_binding') != 2:
    raise ValueError('Both original RMS binding seams required')
text = text.replace('small_sft_residual_rms_binding', 'small_sft62_all_rms_binding')
before = '    return parent.replace_exact(_original_source(source), [\n'
after = before+'        ("\'../small_sft_compressed_mlp_scratch_binding.py\'", "\'../small_sft62_frost_binding.py\'"),\n'
if text.count(before) != 1:
    raise ValueError('Original observed recipe seam required')
text = text.replace(before, after, 1)


def configure_cache(output):
    cache = Path(output)/'cache'
    if not cache.resolve().is_relative_to('/alex/gemma_swe_artifacts'):
        raise ValueError('Per-case vendor compiler caches must stay on Alex')
    os.environ.update(CUDNN_FRONTEND_COMPILED_CACHE=str(cache/'cudnn_frontend'),
        CUDNN_FRONTEND_COMPILED_CACHE_MAX_BYTES=str(256*2**20),
        XDG_CACHE_HOME=str(cache/'xdg'), CUTE_DSL_CACHE_DIR=str(cache/'cute_dsl'))


if __name__ == '__main__':
    import sys
    configure_cache(sys.argv[sys.argv.index('--output')+1])
exec(compile(text, __file__+':observer', 'exec'), globals())
