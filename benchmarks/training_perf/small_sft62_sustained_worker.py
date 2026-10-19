"""Observe the qualified compressed-scratch recipe without saving model binaries."""
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

import small_sft_compressed_mlp_scratch_model_run as recipe

HERE = Path(__file__).resolve().parent


def replace_exact(source, edits):
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Unique sustained source seam required: ' + before)
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Sustained source inverse failed')
    return changed


def runner_source(source, *, screen):
    return replace_exact(source, [
        ('1 <= args.repeats <= 32', '1 <= args.repeats <= 1000'),
        ('    source = PERF / "sft.py"',
         '    source = RESEARCH / "baseline32k-native-sft-loop-v1.py"'),
        ('    output_budget = 2**30', '    output_budget = 4 * 2**30'),
        ('    signal.alarm(180 + 40 * (args.repeats - 1))',
         '    signal.alarm(' + ('220' if screen else '820') + ')'),
        ('    native = load(source, "sft_mfu_native")',
         '    native = load(source, "sft_mfu_native")\n'
         '    native.main = _bind_sustained(native.main, output, rank, UUIDS)'),
    ])


def recipe_source(source):
    source = recipe.rewrite(source)
    return replace_exact(source, [
        ('    source = path.read_text()\n',
         '    source = path.read_text()\n'
         '    source = _install_sustained(source)\n'),
        ('_configure_cache=configure))',
         '_configure_cache=configure, _configure_sustained=_configure_sustained))'),
    ])


def install_sustained(source):
    return replace_exact(source, [
        ('    runner.load = selected\n',
         '    runner.load = selected\n    _configure_sustained(runner)\n'),
    ])


@contextmanager
def evidence_only_exports(torch, training_state, captured):
    """Keep finite/geometry/hash evidence; never write adapter or Adam binaries."""
    record_original = training_state.tensor_record
    save_original = training_state.save_file
    export_original = training_state.export_training_state
    skipped = []
    pending = {}

    def record(value):
        tensor, metadata = record_original(value)
        metadata['sha256'] = hashlib.sha256(
            tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        return tensor, metadata

    def save(tensors, filename, *args, **kwargs):
        path = Path(filename)
        if path.suffix != '.safetensors':
            raise ValueError('Unexpected training-state serializer destination')
        skipped.append(dict(filename=str(path), tensors=len(tensors),
                            bytes=sum(t.numel()*t.element_size() for t in tensors.values())))
        if path.parent.name == 'update17':
            pending.update(tensors)

    def export(parameters, names, optimizer, output, rank, *, gather_adapters=False):
        if gather_adapters:
            raise ValueError('Sustained qualification does not export full adapters')
        metadata = export_original(parameters, names, optimizer, output, rank,
                                   gather_adapters=False)
        if Path(output).name == 'update17' and rank == 2:
            if captured or len(parameters) != 100 or len(pending) != 400:
                raise ValueError('One original update17 RAM snapshot required')
            captured.update({name: pending[f'parameter_{i}'] for i, name in enumerate(names)})
            pending.clear()
        return metadata

    training_state.tensor_record = record
    training_state.save_file = save
    training_state.export_training_state = export
    try:
        yield skipped
    finally:
        if (training_state.tensor_record is not record or training_state.save_file is not save
                or training_state.export_training_state is not export):
            raise RuntimeError('Training-state writer ownership changed')
        training_state.tensor_record = record_original
        training_state.save_file = save_original
        training_state.export_training_state = export_original


def configure_runner(runner, *, screen):
    controller = runner.load(HERE/'research/small_sft_util50_projection_2ms_controller.py',
                             'small_sft62_observer')
    # Use its original142-bracket observer, without its older recipe bindings.
    def bind(original, output, rank, uuids):
        return controller.base.bind_main(original, output, rank, uuids,
            snapshot_update17=not screen, fine_observer=True, screen_updates=2 if screen else None)
    scope = dict(runner.main.__globals__, _bind_sustained=bind)
    changed = runner_source(inspect.getsource(runner.main), screen=screen)
    exec(compile(changed, str(HERE/'small_sft_run.py')+':sustained', 'exec'), scope)
    runner.main = scope['main']


def main():
    if '--profile' in sys.argv or '--repeats' in sys.argv:
        raise ValueError('Only a two-update observer screen or continuous600 is admitted')
    screen = '--screen-updates' in sys.argv
    if screen:
        i = sys.argv.index('--screen-updates')
        if sys.argv[i+1] != '2':
            raise ValueError('The observer screen has exactly two measured updates')
        del sys.argv[i:i+2]
    sys.argv += ['--repeats', '2' if screen else '1000']
    option = sys.argv.index('--compressible-extension')
    extension = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    output = Path(sys.argv[sys.argv.index('--output')+1])
    rank = int(os.environ['LOCAL_RANK'])
    import torch
    import training_state
    captured = {}
    namespace = dict(__name__='__main__', __file__=str(HERE/'small_sft_forward_cache_run.py'),
        _compressed_extension=extension, _install_sustained=install_sustained,
        _configure_sustained=lambda runner: configure_runner(runner, screen=screen))
    with evidence_only_exports(torch, training_state, captured) as skipped:
        try:
            source = recipe_source((HERE/'small_sft_forward_cache_run.py').read_text())
            exec(compile(source, __file__+':recipe', 'exec'), namespace)
        finally:
            output.mkdir(parents=True, exist_ok=True)
            (output/f'rank{rank}.unbind-inputs.json').write_text(
                json.dumps(namespace.get('_unbind_state'), indent=2)+'\n')
            (output/f'rank{rank}.binary-export-policy.json').write_text(json.dumps(dict(
                skipped=skipped, model_binaries_written=0,
                update17_RAM_adapter_count=len(captured),
                scope='Finite/hash evidence retained; adapter/Adam binary writes disabled.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
