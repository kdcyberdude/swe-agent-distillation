"""Freeze native/fast/native model diagnostics after the normalized CPU gate."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'
SOURCE = HERE.parent / 'fast_prefill_source_v357'
PARENT = HERE.parent / 'mtp4_M32_joint_v301'
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    cpu = read(HERE / 'CPU_job_v367.json')
    queued = QUEUE / cpu['label']
    receipt, report = read(queued / 'receipt.json'), read(queued / 'worker/report.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out'] and report['passed']
    assert report['fast_forward_fixture_passed'] and not report['CUDA_initialized'] and report['GPU_calls'] == 0
    assert read(queued / 'launch.json')['source_sha256'] == cpu['source_sha256']
    assert all(sha(path) == digest and sha(queued / 'sources' / digest) == digest
        for path, digest in cpu['source_sha256'].items())
    overlay = read(SOURCE / 'overlay_CPU_v366.json')
    assert overlay['passed'] and overlay['exact_native_HF_override_executed']
    assert overlay['native_draft_derivation_body_executed']
    assert overlay['normalized_assistant_model_type'] == 'gemma4_mtp'
    assert overlay['normalized_assistant_shared_layers'] == 0 and overlay['normalized_assistant_max_len'] == 32768
    assert sha(overlay['private_overlay']) == overlay['private_overlay_sha256']
    assert shutil.disk_usage('/alex').free >= 40 * 2**30
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    from inference_adk_qat_fast_prefill_witness import options
    # Compare actual constructor expressions to the established MTP4/M32 control.
    parent = CODE / 'inference_adk_qat_mtp_prefill_witness.py'
    tree = ast.parse(parent.read_text())
    call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name) and node.func.id == 'LLM')
    namespace = dict(model=Path('/model'), assistant=Path('/reference/assistant'))
    old = {item.arg: eval(compile(ast.Expression(item.value), '<native-constructor-expression>', 'eval'), namespace)
        for item in call.keywords}
    new = options('/reference/assistant', False)
    expected = copy.deepcopy(old)
    del expected['scheduler_cls']  # The strict observer still rejects fast-prefill.
    expected['worker_extension_cls'] = new['worker_extension_cls']
    expected['kv_sharing_fast_prefill'] = False
    assert new == expected
    assert options('/reference/assistant', True) == new | dict(kv_sharing_fast_prefill=True)
    write(HERE / 'constructor_binding_v368.json', dict(passed=True,
        original_constructor_kwargs=old, diagnostic_native_kwargs=new,
        diagnostic_fast_kwargs=options('/reference/assistant', True),
        parent_source_sha256=sha(parent),
        scope='Actual native constructor expressions and new options. Model construction is not executed. '
            'Relative to the prior control, omit the unsupported strict observer equally in all phases, '
            'add the read-only forwarding observer, and make defaultFalse explicit. Only fast-prefill toggles between phases.'))
    write(HERE / 'CPU_regression_v364.json', dict(passed=True, tests=12, seconds=.14,
        source_sha256={str(path): sha(path) for path in
            (CODE / 'inference_adk_qat_fast_prefill_witness.py', CODE / 'test_inference_adk_qat_fast_prefill_witness.py')},
        command='env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --offline '
            '--no-project --python /usr/bin/python3 --with pytest python -B -m pytest -q -p no:cacheprovider '
            '--basetemp=/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/fast_prefill_pytest_v364 '
            'benchmarks/training_perf/test_inference_adk_qat_fast_prefill_witness.py',
        scope='Constructor/stop/output/native-repeat/completeness and actual Docker argv replay, execution mocked.'))
    decision = dict(
        decision='Resolve whether exact native Gemma4 fast-prefill composes with the original native MTP4/QAT/'
            'BF16/V2/uni/async/M32 runtime under the narrowly scoped private normalized-config exception. '
            'Three sequential native/fast/native engines per architecture; preserve the five original '
            'long-actor-input/natural-stop/seed42 controls. Require actual reduced target rows, native '
            'MTP proposal/standard verification and target sharing, and independently compare repeatability '
            'versus candidate token/stop equality. Retain all failed and partial phases.',
        cost='Two independent GPU0/2 diagnostics,4CPUs/22GiB Docker/24GiB queue each,380s child/420s whole. '
            'No actor workspaces. Expected storage below4GiB per job; at least40GiB at preparation and32GiB '
            'before every phase. Explicit canonical UUID leases, no GPU6. All outputs/caches stay onAlex.',
        cheaper_evidence='Reuse344native CPU routing checks, exact native HF normalization/length clamp and '
            'draft derivation,64guard cases,12launch/comparison regressions, and the passed actual-image '
            'CPU367 native imports/forwarding/failure/count fixture. These cannot prove native constructor, '
            'backend/metadata, assistant cache composition or real model output correctness.',
        limits='Experimental config exception is mounted privately; no installed/live source mutation. '
            'Native model/proposal/verifier/kernel bodies stay unchanged. The current strict work observer '
            'is omitted equally in all phases and remains strict; no skipped-prefix work receives MFU credit. '
            'No fixed-work timing, numerical/FP64, full task-quality, DP6/graphs, power/bandwidth, '
            'or600second/>50percent qualification. No full ADK retry follows automatically.')
    write(HERE / 'GPU_admission_v368.json', decision)
    added = [Path(__file__), HERE / 'constructor_binding_v368.json', HERE / 'CPU_regression_v364.json',
        HERE / 'GPU_admission_v368.json', HERE / 'CPU_job_v367.json',
        queued / 'receipt.json', queued / 'worker/report.json', queued / 'worker/completion.json']
    package = read(SOURCE / 'image_package_path_v363.json')['package_root']
    for arch in ('sm120', 'sm89'):
        job, spec = read(PARENT / f'{arch}_job_v309.json'), read(PARENT / f'{arch}_spec_v309.json')
        assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
        assert all(sha(path) == digest for path, digest in job['source_sha256'].items())
        work = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017') / f'fast_prefill_MTP4_{arch}_v368/work'
        assert not work.parent.exists()
        spec.update(work=str(work), container=f'e2b-fast-prefill-MTP4-{arch}-v368',
            overlay=overlay['private_overlay'], overlay_sha256=overlay['private_overlay_sha256'],
            overlay_destination=package + '/config/vllm.py')
        spec['source_sha256'].update(cpu['source_sha256'])
        spec['source_sha256'].update({str(path): sha(path) for path in added})
        spec_path = HERE / f'{arch}_spec_v368.json'
        write(spec_path, spec)
        job.update(label=f'adk-e2b-qat-fast-prefill-MTP4-{arch}-20261019-v368',
            command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(CODE / 'inference_adk_qat_fast_prefill_witness.py'),
                '--spec', str(spec_path), '--output', '{output}'], decision=' '.join(decision.values()))
        job['source_sha256'].update({path: digest for path, digest in spec['source_sha256'].items()
            if Path(path).is_relative_to(ROOT)})
        job['source_sha256'][str(spec_path)] = sha(spec_path)
        validate(job)
        write(HERE / f'{arch}_job_v368.json', job)
        print(json.dumps(dict(prepared=True, label=job['label'], source_pins=len(job['source_sha256']), enqueued=False)))
