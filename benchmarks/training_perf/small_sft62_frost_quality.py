"""Original two-seed matched17 quality and cold costs for the new primal."""
import os
from pathlib import Path

import small_sft62_all_rms_quality as original
from small_sft62_frost_proofs import providers
from small_sft62_sustained_worker import replace_exact


def train_source():
    return replace_exact(original.placement.train_source(), [
        ('small_sft62_all_rms_aux_worker.py', 'small_sft62_frost_aux_worker.py')])


if __name__ == '__main__':
    scope = dict(original.placement.original.main.__globals__, _quality_accepts=original.quality_accepts)
    exec(compile(train_source(), __file__+':train', 'exec'), scope)
    native = scope['train']
    def train(mode, seed, output, extension, cores, descriptors, deadline):
        caches = {key:str(Path(output)/'cache'/name) for key, name in (
            ('CUDNN_FRONTEND_COMPILED_CACHE', 'cudnn_frontend'),
            ('CUTE_DSL_CACHE_DIR', 'cute_dsl'), ('XDG_CACHE_HOME', 'xdg'))}
        if any(Path(path).exists() for path in caches.values()):
            raise ValueError('All new vendor compiler caches must start empty per cold case')
        case, descriptor = native(mode, seed, output, extension, cores, descriptors, deadline)
        try:
            case['initially_empty_compile_caches'].update(caches)
            if mode == 'current':
                case['FROST_provider_proofs'] = providers(output, 17)
            return case, descriptor
        except BaseException:
            os.close(descriptor)
            raise
    scope['train'] = train
    exec(compile(original.main_source(), __file__+':quality', 'exec'), scope)
    scope['main']()
