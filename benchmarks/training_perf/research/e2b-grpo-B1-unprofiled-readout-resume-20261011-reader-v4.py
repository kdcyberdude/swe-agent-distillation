"""Close the unprofiled B1 pair with the original scalar validators; no GPU reads."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import time

H = Path(__file__).resolve().parent
PREFIX = 'e2b-grpo-B1-unprofiled-readout-resume-20261011-'
ORIGINAL = H / 'e2b-grpo-B1-base-gemv-fusion-actor-actual-readout-resume-20261011-reader-v1.py'
ORIGINAL_SHA = 'd1708dae2f72683eace809846eebbb580987e1c2fbfdfc075bd38a023f5b2a09'
LABEL = 'e2b_grpo_B1_base_epilogue_unprofiled_graph1_actor_resume_20261011_gpu0_v1'
PREREQUISITE = H / 'e2b-grpo-B1-base-gemv-fusion-actor-actual-readout-resume-20261011-prerequisite-v1.json'
PREREQUISITE_SHA = '783dc38831e27a23f9dd540527320bffc37bb3ba3785f4ccf06d6f0d26051be5'


def provider():
    raw = ORIGINAL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ORIGINAL_SHA:
        raise ValueError('Exact previously reviewed scalar reader')
    source = raw.decode()
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    original_run = ast.get_source_segment(source, node)
    # Only the admitted phase and report change. Request, q/RNG, source, terminal,
    # owner and cleanup checks are inherited with an exact inverse below.
    changes = (
        ("plan['fusion_phase'] == 'represented_operands'", "plan['fusion_phase'] == 'unprofiled_pair'"),
        ("plan['fusion_numerical_prerequisite'] is None", "plan['fusion_numerical_prerequisite'] == expected_prerequisite"),
        ("summary = validate_reports(numerical)", "summary = validate_unprofiled(numerical, reads, plan, original_identity)"),
        ("schema='e2b_B1_actual_actor_represented_operand_reviewed_prerequisite_v1'", "schema='e2b_B1_unprofiled_actor_retained_readout_v1'"),
        ("actual_post_request_GPU_replay_operands=True", "actual_post_request_GPU_replay_operands=False"),
        ("GPU_replay_ordinal_delta=336", "GPU_replay_ordinal_delta=None"),
        ("sum(r['exact_pair_unequal'] for r in numerical['reports'])", "unknown_exact_coordinate_count"),
        ("'Producer GPU-computed predeclared bounds independently checked as JSON scalars; last copied operand per affected projection, not every token/operand'", "'Prior exact represented-operand prerequisite reused; no new numerical capture in this pair'"),
        ("diagnostic_observer_overhead=True", "diagnostic_observer_overhead='Original head/q/RNG/commit observers retained; operand copies and ordinals disabled'"),
        ("fresh_root_unprofiled_dispatch_still_required=True", "fresh_root_unprofiled_dispatch_still_required=False"),
    )
    changed = original_run
    for before, after in changes:
        if changed.count(before) != 1:
            raise ValueError('One exact inherited phase/report seam')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(changes):
        inverse = inverse.replace(after, before, 1)
    if inverse != original_run:
        raise ValueError('All inherited original request and ownership checks preserved')
    namespace = {'__file__': str(ORIGINAL), '__name__': 'retained_scalar_reader'}
    exec(compile(source, str(ORIGINAL), 'exec'), namespace)
    namespace['LABEL'] = LABEL
    namespace['JOB'] = namespace['ROOT'] / 'benchmarks/results/training_perf/gpu_queue/jobs' / LABEL
    namespace['unknown_exact_coordinate_count'] = None
    namespace['expected_prerequisite'] = dict(path=str(PREREQUISITE), bytes=19042, sha256=PREREQUISITE_SHA)

    def validate_unprofiled(numerical, reads, plan, identity):
        namespace['require'](numerical is None, 'No copied-operand report in unprofiled phase')
        prerequisite = reads.pinned(plan['fusion_numerical_prerequisite'])
        namespace['require'](prerequisite['passed'] is True
            and prerequisite['binding_sha256'] == namespace['BINDING_SHA']
            and prerequisite['original_identity'] == identity
            and prerequisite['actual_post_request_GPU_replay_operands'] is True
            and prerequisite['native_candidate_FP32_conditioning_passed'] is True,
            'Exact earlier actual replay operand numerical prerequisite')
        return prerequisite['numerical_summary']

    namespace['validate_unprofiled'] = validate_unprofiled
    exec(compile(changed, str(__file__) + ':inherited_request_checks', 'exec'), namespace)
    return namespace


def main():
    if os.sys.argv[1:] != ['--read']:
        print(json.dumps(dict(default_off=True, actual_reads=0)))
        return
    if os.sched_getaffinity(0) != {46} or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or any(
        os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')):
        raise ValueError('Declared CPU46/no CUDA/one math thread')
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    out = H / (PREFIX + 'result-v1.json')
    if out.exists():
        raise ValueError('Create-only retained result')
    began = time.monotonic()
    ns = provider()
    reads = ns['Reads']()
    result = ns['run'](reads)
    reads.read(ORIGINAL, ORIGINAL_SHA)
    for arm in ('native', 'candidate'):
        sampler = ns['rpc'](reads.read(ns['JOB'] / f'worker/{arm}/original.sampler.json'))
        if arm == 'candidate':
            ns['require'](sampler['fusion_actual_operand_numerical'] is None
                and sampler['private_expand_binding']['capture_operands'] is False,
                'No copied operands or ordinal writes in unprofiled candidate')
        else:
            ns['require']('fusion_actual_operand_numerical' not in sampler
                and sampler['private_expand_binding']['installed'] is False,
                'Native arm has no private operand observer')
        row = result['arms'][arm]
        row['output_tokens_per_second'] = row['completion_tokens'] / row['request_wall_seconds']
    native, candidate = (result['arms'][arm] for arm in ('native', 'candidate'))
    result.update(refreshed_utc=datetime.now(timezone.utc).isoformat(),
        measured_request_throughput_ratio=candidate['output_tokens_per_second'] / native['output_tokens_per_second'],
        measurement_scope='Single original actor request per arm; different completions, original observers retained, no learner or whole-cycle measurement',
        decision='Do not promote: candidate throughput is lower in this retained pair; move to original-request concurrency rather than repeat for a favorable result',
        MFU=None, DRAM_bandwidth=None, PCIe_bandwidth=None, board_energy=None,
        source_inverse_verified=True,
        resources=dict(CPU=46, wall_seconds=time.monotonic()-began,
                       peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    with out.open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(passed=True, output=str(out), bytes=out.stat().st_size,
                         arms=result['arms'], ratio=result['measured_request_throughput_ratio'])))


if __name__ == '__main__':
    main()
