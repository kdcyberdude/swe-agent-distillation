"""Prepare two bounded installed-Humming operation jobs after the MTP profile audit."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
BASE = PREP.parent
ROOT = HERE.parents[5]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    if path.exists():
        assert read(path) == value
        return
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    closed_path = PREP/'mtp_uni_nsys_v261/closed_audit.json'
    closed = read(closed_path)
    inventory = BASE/'runs_mtp_uni_nsys_v261'/Path(closed['run']).name/'nsys_kernel_inventory_v266.json'
    kernels = read(inventory)
    assert closed['source_pins_verified'] == 382
    assert closed['native_speculation_counter_evidence']['all_six_ranks_exercised']
    assert kernels['passed'] and kernels['database_sha256'] == closed['GPU_profile']['sha256']
    assert len(kernels['per_gpu']) == 6
    assert all(g['name_heuristic_group_percent']['marlin'] > 35 for g in kernels['per_gpu'])
    cpu = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/humming_projection_CPU_v273')
    proof = read(cpu/'receipt.json')
    assert proof['exit_code'] == 0 and proof['no_GPU_devices']
    assert '17 passed' in (cpu/'stdout.txt').read_text()
    assert all(sha(Path(path)) == digest for path,digest in proof['source_sha256'].items())
    review = read(HERE/'source_preflight_v274.json')
    assert review['passed'] and len(review['commands']) == 2
    assert all(sha(Path(path)) == digest for path,digest in review['source_sha256'].items())
    reviewed = {row['source']:row['current_sha256'] for row in review['helper_reviews']}
    assert all(sha(Path(path)) == digest for path,digest in reviewed.items())
    for name in ('receipt.json', 'stdout.txt', 'stderr.txt'):
        shutil.copyfile(cpu/name, HERE/('CPU_'+name))
    contract = dict(
        reason='V261 independently closed same-capture inventory assigns40.16–46.63% of summed named-kernel time to Marlin. '
               'Graph internals remain unattributed. V39 Triton/cache evidence does not test installed Humming.',
        evidence_sha256={str(p):sha(p) for p in (closed_path, inventory,
            PREP/'projection_operation_v39/readout.json', PREP/'w4a16_source_v269/historical_reuse.json')},
        input='Exactly the original six represented BF16 projection matrices and original signed int4/BF16-group32 weights. '
              'M128/M8192; original64 rows/all output columns against unchanged represented-weight FP64 references.',
        providers=['Native Marlin FP32 reduction/no atomics', 'Installed Humming FP32 accumulation'],
        accumulation='No TF32, FP16/BF16 reduced reduction, activation requantization or batch-invariance mode. '
                     'Require actual resulting Humming use_f16_accum=False config. Preserve original Q/K/V and gate/up partitions.',
        numerical_gate=read(PREP/'projection_operation_v37/prospective_contract.json')['numerical_gate'],
        timing='10 warm/10 evicted256MiB eager calls in rotated order, GPU and synchronized wall; preparation and first call excluded. '
               'Numerically failing cases are not timed. This is not a CUDA-graph or serving comparison.',
        cost_bound=dict(jobs=2, physical_GPUs=[0,2], seconds_per_job=420, worker_seconds=380,
            cleanup_seconds=20, CPU_per_job=4, host_RAM_GiB=24, container_RAM_GiB=22),
        cheaper_evidence='CPU metadata/precision/lifecycle17 regressions pass. Eligibility and static source inspection cannot '
                         'establish compiled signed-weight semantics, finite FP64 errors or GPU speed on either architecture.',
        quality='The user-corrected zero-loss paired population protocol remains unchanged. No every-previous-answer gate, '
                'positive loss allowance, full-model/accuracy qualification or ADK MFU promotion follows from this operation test.',
        whole_model_trial_admitted=False)
    write(HERE/'prospective_contract.json', contract)
    additions = [Path(__file__), HERE/'prospective_contract.json']
    additions += [HERE/name for name in ('source_preflight_v274.py','source_preflight_v274.json',
                                         'prepare_initial_v273.py','initial_preparation_failure.json')]
    additions += [HERE/('CPU_'+name) for name in ('receipt.json','stdout.txt','stderr.txt')]
    additions += [ROOT/'benchmarks/training_perf'/name for name in
                  ('inference_adk_qat_humming_probe.py','test_inference_adk_qat_humming_probe.py')]
    additions += [closed_path, inventory, PREP/'w4a16_source_v269/historical_reuse.json']
    additions += [PREP/'w4a16_source_v269'/name for name in
                  ('receipt.json','humming_helper_receipt_v270.json','humming_utility_receipt_v272.json',
                   'humming_schema_init_receipt_v272.json','humming_schemas_receipt_v272.json')]
    for arch, gpu in (('sm120',0), ('sm89',2)):
        old = read(PREP/f'projection_operation_v39/{arch}_job.json')
        sources = {path:digest for path,digest in old['source_sha256'].items()
                   if path != str(PREP/f'projection_operation_v39/{arch}_spec.json')}
        assert all(sha(Path(path)) == reviewed.get(path,digest) for path,digest in sources.items())
        sources.update(reviewed)
        sources.update({str(p):sha(p) for p in additions})
        spec = read(PREP/f'projection_operation_v39/{arch}_spec.json')
        spec.update(work=f'/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/humming_projection_{arch}_v273/work',
            container=f'gemma-qat-humming-projection-{arch}-v273', source_sha256=sources)
        assert spec['gpu'] == gpu and not Path(spec['work']).exists()
        spec_path = HERE/f'{arch}_spec.json'
        write(spec_path, spec)
        sources = sources | {str(spec_path):sha(spec_path)}
        job = dict(label=f'adk-e2b-qat-humming-projection-{arch}-20261018-v273', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=420,
            command=[str(ROOT/'benchmarks/.venv/bin/python'),
                str(ROOT/'benchmarks/training_perf/inference_adk_qat_humming_probe.py'),
                '--spec',str(spec_path),'--output','{output}'], source_sha256=sources,
            decision='Two bounded original-input operation comparisons justified by the independently audited MTP profile. '
                     'Original native Marlin versus installed Humming only; no Triton/cache repeat. '
                     '17 CPU metadata/precision/lifecycle regressions pass; metadata/communication mocks are CPU-only. '
                     'Actual GPU workers use real native world1 NCCL/configuration and no arithmetic mocks. '
                     'Keep original12 FP64 cases, group32/BF16 represented weights, BF16 inputs, rounding-aware thresholds '
                     'and FP32 accumulation. Use original fused partitions, actual compute config, natural output shape '
                     'and finite checks.10warm/10evicted eager timings only after numerics pass. '
                     'One leasedGPU0 or2/4CPU/22GiB container/24GiB host/380s worker+20s cleanup/420s queue; GPU6 excluded. '
                     'No serving switch, CUDA-graph, full-model, task-quality or MFU promotion.')
        write(HERE/f'{arch}_job.json', job)
        print(json.dumps(dict(architecture=arch, source_pins=len(sources), label=job['label'])))
