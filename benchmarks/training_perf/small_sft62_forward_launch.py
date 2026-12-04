"""Keep vendor compiler caches inside this admitted job's Alex directory."""
import json
import os
from pathlib import Path
import sys


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] != '--worker':
        raise ValueError('Explicit component worker required')
    worker = Path(sys.argv[2]).resolve()
    if worker.parent != Path(__file__).resolve().parent or worker.name not in (
            'small_sft62_frost_forward_probe.py', 'small_sft62_fullqk_probe.py'):
        raise ValueError('Only the two bounded component workers are admitted')
    del sys.argv[1:3]
    output = Path(sys.argv[sys.argv.index('--output')+1])
    cache = output.parent/'cache'
    if not cache.resolve().is_relative_to('/alex/gemma_swe_artifacts'):
        raise ValueError('Compiler caches must live on Alex')
    variables = dict(CUDNN_FRONTEND_COMPILED_CACHE=str(cache/'cudnn_frontend'),
        CUDNN_FRONTEND_COMPILED_CACHE_MAX_BYTES=str(256*2**20),
        XDG_CACHE_HOME=str(cache/'xdg'), CUTE_DSL_CACHE_DIR=str(cache/'cute_dsl'))
    os.environ.update(variables)
    (output.parent/'component-cache-policy.json').write_text(json.dumps(dict(
        variables=variables, scope='Per-job compiler/runtime cache roots only; no model/adapter/Adam exports.'), indent=2)+'\n')
    sys.argv[0] = str(worker)
    exec(compile(worker.read_text(), str(worker), 'exec'),
         dict(__name__='__main__', __file__=str(worker)))
