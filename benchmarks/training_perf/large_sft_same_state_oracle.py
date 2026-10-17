"""Unchanged selected-FP64 oracle for retained fixed-checkpoint captures."""
import inspect
import math
from pathlib import Path

try:
    from . import large_sft_capture_oracle_probe as oracle
    from . import large_sft_same_state_diagnostic as diagnostic
except ImportError:
    import large_sft_capture_oracle_probe as oracle
    import large_sft_same_state_diagnostic as diagnostic

base = diagnostic.base


def validate_capture(manifest, initial, summary, plan, rank, layer):
    expected_digest = plan['diagnostic_initial_adapter_sha256']
    if (plan.get('mode') != 'same_state_diagnostic'
        or [rank, layer] not in diagnostic.CAPTURE_POINTS
        or plan.get('diagnostic_attention_captures') != diagnostic.CAPTURE_POINTS
        or plan.get('diagnostic_seed') != 7
        or manifest.get('rank') != rank or manifest.get('layer') != layer
        or initial.get('rank') != rank or summary.get('rank') != rank
        or not initial.get('initial_adapter_match')
        or not summary.get('diagnostic_complete')
        or summary.get('optimizer_steps') != 0 or summary.get('measured_updates') != 0
        or summary.get('seed') != 7 or not summary.get('rng_unchanged')
        or summary.get('rng_before') != summary.get('rng_after')
        or summary.get('rng_before') != {'CPU':initial.get('CPU_RNG_sha256'), 'CUDA':initial.get('CUDA_RNG_sha256')}
        or summary.get('captured_layers') != [layer]
        or any(record.get('initial_adapter_sha256') != expected_digest for record in (manifest, initial, summary))
        or summary.get('final_adapter_sha256') != expected_digest
        or initial.get('source_sha256') != plan['source_sha256']
        or manifest.get('source_sha256') != plan['source_sha256']):
        raise ValueError('Fixed-checkpoint capture identity, RNG or completion differs')
    window = None if layer == 59 else 1024
    dim, kv = (512, 4) if window is None else (256, 16)
    total = plan['operation']['actual_tokens'][rank]
    shapes = dict(Q=[1,32,total,dim], K=[1,kv,total,dim], V=[1,kv,total,dim], gO=[1,total,32,dim])
    if (manifest.get('window') != window or manifest.get('scale') != 1.0
        or manifest.get('dropout') != 0.0 or set(manifest.get('tensors', {})) != set(shapes)
        or manifest.get('stage') != 'Immediately before actual same-state core.vjp'):
        raise ValueError('Original attention semantics or capture stage differs')
    for name, shape in shapes.items():
        meta = manifest['tensors'][name]
        if (meta.get('shape') != shape or meta.get('dtype') != 'torch.bfloat16'
            or len(meta.get('stride', [])) != 4 or meta['stride'][-1] != 1
            or any(type(s) is not int or s < 0 for s in meta['stride'])
            or meta.get('logical_bytes') != 2*math.prod(shape)):
            raise ValueError('Captured BF16 geometry differs')
    return window, total, kv


def load_capture(job, rank, layer):
    closure, queue, outer = (base.read(job/name) for name in ('receipt.json', 'job.json', 'launch.json'))
    worker = job/'worker'
    planpath = Path(queue['command'][queue['command'].index('--plan')+1])
    digest = queue['source_sha256'][str(planpath)]
    plan = base.read(job/'sources'/digest)
    oracle.validate_launch_join(queue, closure, outer, base.read(worker/'launch.json'), plan,
        base.sha(job/'job.json'), digest, worker)
    controller = base.read(worker/'summary.json')
    if (closure.get('exit_code') != 0 or closure.get('reason') != 'completed'
        or closure.get('timed_out') or not closure.get('finished_utc')
        or not controller.get('passed') or not controller.get('diagnostic_complete')
        or controller.get('warmup_optimizer_updates') != 0 or controller.get('measured_updates') != 0):
        raise ValueError('Successful closed zero-update diagnostic required')
    for digest in queue['source_sha256'].values():
        if base.sha(job/'sources'/digest) != digest:
            raise ValueError('Archived diagnostic source changed')
    paths = [worker/'diagnostics'/name for name in (
        f'rank{rank}.layer{layer}.manifest.json', f'rank{rank}.initial-diagnostic.json', f'rank{rank}.diagnostic-summary.json')]
    manifest, initial, summary = (base.read(path) for path in paths)
    geometry = validate_capture(manifest, initial, summary, plan, rank, layer)
    for meta in manifest['tensors'].values():
        path = Path(meta['path'])
        if not path.resolve().is_relative_to((worker/'diagnostics').resolve()) or base.sha(path) != meta['sha256']:
            raise ValueError('Retained tensor identity/path differs')
    evidence_paths = [job/'receipt.json', job/'job.json', job/'launch.json', worker/'launch.json',
                      job/'sources'/queue['source_sha256'][str(planpath)], worker/'summary.json', *paths]
    return manifest, geometry, {str(path):base.sha(path) for path in evidence_paths}, initial


SEAMS = (
    ("choices=[0,5,59],required=True)", "choices=[7,10,59],required=True)\n    parser.add_argument('--capture-rank',type=int,choices=[2,3,4,5],required=True)"),
    ("choices=VARIANTS,default='joined_pack'", "choices=['native_pack'],default='native_pack'"),
    ("schema='actual_capture_selected_oracle_v1'", "schema='same_state_capture_selected_oracle_v1'"),
    ("layer=args.layer,rank=2,GPU_calls=0", "layer=args.layer,rank=args.capture_rank,GPU_calls=0"),
    ('load_diagnostic_metadata(args.diagnostic_job.resolve(),args.layer)',
     '_load_capture(args.diagnostic_job.resolve(),args.capture_rank,args.layer)'),
)


def render_main(source):
    for before, after in SEAMS:
        source = diagnostic.diagnostic.replace_once(source, before, after)
    return source


def main():
    function = diagnostic.diagnostic.private_function(render_main(inspect.getsource(oracle.main)),
        {**oracle.__dict__, '_load_capture':load_capture}, 'main', str(__file__)+':main')
    function()


if __name__ == '__main__':
    main()
