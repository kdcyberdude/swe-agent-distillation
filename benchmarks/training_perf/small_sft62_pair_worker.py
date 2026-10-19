"""Matched17 native/current producer with exact state retained only in RAM."""
import argparse
import inspect
import json
import os
from pathlib import Path
import sys

import small_sft62_sustained_worker as shared

HERE = Path(__file__).resolve().parent


def configure(runner, seed):
    def selected(native):
        if seed == 11:
            source = shared.replace_exact(inspect.getsource(native.main), [
                ('    torch.manual_seed(7)', '    torch.manual_seed(11)'),
            ])
            scope = dict(native.main.__globals__)
            exec(compile(source, __file__+':seed11', 'exec'), scope)
            native.main = scope['main']
        return native
    source = shared.replace_exact(inspect.getsource(runner.main), [
        ('    native = load(source, "sft_mfu_native")',
         '    native = _select_native_seed(load(source, "sft_mfu_native"))'),
        ('    signal.alarm(180 + 40 * (args.repeats - 1))', '    signal.alarm(600)'),
    ])
    scope = dict(runner.main.__globals__, _select_native_seed=selected)
    exec(compile(source, __file__+':runner', 'exec'), scope)
    runner.main = scope['main']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('native', 'current'), required=True)
    p.add_argument('--seed', type=int, choices=(7, 11), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--extension', type=Path)
    p.add_argument('--state-socket', type=Path, required=True)
    p.add_argument('--state-token', required=True)
    a = p.parse_args()
    if (a.mode == 'current') != bool(a.extension):
        raise ValueError('Only the current producer requires the compressed allocator extension')
    output = a.output.resolve()
    rank = int(os.environ['LOCAL_RANK'])
    sys.argv = [__file__, '--output', str(output), '--repeats', '17', '--candidate',
        'hybrid' if a.mode == 'native' else 'optimized', '--attention-cache']
    if a.mode == 'current':
        sys.argv.append('--resident-cache')
    import torch
    import training_state
    full = {}
    with shared.evidence_only_exports(torch, training_state, {}) as skipped:
        original_save = training_state.save_file
        def capture(tensors, filename, *args, **kwargs):
            original_save(tensors, filename, *args, **kwargs)
            if rank == 2 and Path(filename) == output/'rank2.training-state.safetensors':
                full.update(tensors)
        training_state.save_file = capture
        try:
            if a.mode == 'native':
                import small_sft_run as runner
                configure(runner, a.seed)
                runner.main()
            else:
                namespace = dict(__name__='__main__', __file__=str(HERE/'small_sft_forward_cache_run.py'),
                    _compressed_extension=a.extension, _install_sustained=shared.install_sustained,
                    _configure_sustained=lambda runner: configure(runner, a.seed))
                source = shared.recipe_source((HERE/'small_sft_forward_cache_run.py').read_text())
                try:
                    exec(compile(source, __file__+':recipe', 'exec'), namespace)
                finally:
                    output.mkdir(parents=True, exist_ok=True)
                    (output/f'rank{rank}.unbind-inputs.json').write_text(
                        json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
        finally:
            if training_state.save_file is not capture:
                raise RuntimeError('State-capture writer ownership changed')
            training_state.save_file = original_save
    (output/f'rank{rank}.binary-export-policy.json').write_text(json.dumps(dict(
        skipped=skipped, model_binary_disk_exports=0, RAM_state_tensors=len(full)), indent=2)+'\n')
    if rank == 2:
        if len(full) != 400:
            raise ValueError('Actual400 adapter/Adam state tensors required')
        from small_sft62_state_channel import send_state
        send_state(full, output/'rank2.training-state.json', a.state_socket, a.state_token)


if __name__ == '__main__':
    main()
