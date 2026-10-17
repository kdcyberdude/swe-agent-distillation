"""Diagnostic sparse-score recipe with operand-shape CPU scopes on one rank."""
import json
import os
from pathlib import Path
import sys

import small_sft_sparse_score_run as recipe


def rewrite(source):
    source = recipe.rewrite(source)
    before = '        return module\n'
    after = "        if path.name == 'sft.py':\n            module = _shape_native(module)\n" + before
    marker = '    edits = [\n'
    inserted = marker + '        ' + repr((before, after)) + ',\n'
    namespace = "dict(__name__='__main__', __file__=str(path), _configure_cache=configure))"
    supplied = "dict(__name__='__main__', __file__=str(path), _configure_cache=configure, _shape_native=_shape_native))"
    if source.count(marker) != 1 or source.count(namespace) != 1:
        raise ValueError('Exact current native-loader recipe required')
    changed = source.replace(marker, inserted, 1).replace(namespace, supplied, 1)
    if changed.replace(inserted, marker, 1).replace(supplied, namespace, 1) != source:
        raise ValueError('Shape profile source inverse failed')
    return changed


if __name__ == '__main__':
    if '--profile' not in sys.argv:
        raise ValueError('Operand scopes require diagnostic profiling')
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    selected = int(sys.argv[sys.argv.index('--profile-rank') + 1]) if '--profile-rank' in sys.argv else 2
    output = Path(sys.argv[sys.argv.index('--output') + 1])

    def configure(module):
        if rank != selected:
            return module
        original = module.main

        def main():
            from small_sft_shape_profile import ShapeScopes
            scopes = ShapeScopes()
            completed = False
            try:
                with scopes:
                    result = original()
                completed = True
                return result
            finally:
                output.mkdir(parents=True, exist_ok=True)
                (output / f'rank{rank}.shape-scopes.json').write_text(json.dumps(dict(
                    diagnostic=True, completed=completed, counts=dict(scopes.counts),
                    scope='CPU labels only; operands pass unchanged through their original ATen operation. No tensor references retained, copies, CUDA fences or shape-profiler retention.'), indent=2) + '\n')
        module.main = main
        return module

    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    exec(compile(rewrite(path.read_text()), __file__ + ':recipe', 'exec'),
         dict(__name__='__main__', __file__=str(path), _shape_native=configure))
