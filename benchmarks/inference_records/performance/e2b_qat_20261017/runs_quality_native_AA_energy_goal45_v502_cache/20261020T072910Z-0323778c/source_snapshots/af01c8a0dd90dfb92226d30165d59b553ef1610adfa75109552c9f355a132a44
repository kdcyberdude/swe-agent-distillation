"""Prepare paired GPU witnesses only after the real CPU302 import gate passes."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PRIOR = HERE.parent/'mtp4_native_v279'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


if __name__ == '__main__':
    cpu = read(HERE/'CPU_job_v302.json')
    queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/cpu['label']
    receipt,report = read(queue/'receipt.json'),read(queue/'worker/report.json')
    assert receipt['exit_code']==0 and not receipt['timed_out'] and report['passed']
    assert report['actual_installer_imports_and_source_guards_passed']
    assert report['combined_local_policy_installed'] and report['policy_toggle_preserves_MTP_hooks']
    assert report['native_forwarding_bodies_mocked'] and not report['CUDA_initialized'] and report['GPU_calls']==0
    assert all(sha(Path(p))==digest for p,digest in cpu['source_sha256'].items())
    assert read(queue/'launch.json')['source_sha256']==cpu['source_sha256']
    binding = read(HERE/'argv_binding_CPU_v303.json')
    assert binding['passed'] and binding['constructor_identity_except_worker_extension']
    assert all(sha(Path(p))==digest for p,digest in binding['source_sha256'].items())
    static = read(HERE.parent/'mtp4_M32_composition_source_v296.json')
    assert all(sha(Path(p))==digest for p,digest in static['source_sha256'].items())
    assert all(read(Path(row['path']))['passed'] and sha(Path(row['path']))==row['sha256']
        for row in static['reused_operation_model_proofs'])
    entry = ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_prefill_witness.py'
    decision = dict(
        decision='Compare native MTP4 with the unchanged qualified M32 policy disabled/enabled in one eager engine on each architecture. Require all five original emitted-ID/stop pairs, actual selected M32 calls and native proposal/standard verification/sharing. Independently reconcile all10 real response IDs, actual cache hits, cursors and target FLOPs. Preserve every failure and partial outcome.',
        cost='Two independent physical GPU0/2 diagnostics, each4CPU/22GiB Docker/24GiB queue/420s whole-job,380s child plus bounded cleanup. GPU6 excluded. No six-GPU ADK performance job follows automatically.',
        cheaper_evidence='Real CPU installer/import/forwarding gate, actual Docker/entry/constructor replays and unchanged separate MTP4/M32 operation/model proofs cannot establish combined GPU execution, selected kernels, native acceptance/stop behavior or target accounting. The constructor matches the original qualified MTP4 witness except its explicit combined extension.',
        contract='Original QAT/BF16 target, verified BF16 assistant, native V2/uni/async/MTP4/standard,12seq/P8192/.65VRAM/32K/eager, original128/1/2/17 greedy and cached temperature0.2/top-p0.95/seed42 cap128. Reset prefix cache between phases. Cache-hit equality is descriptive; actual hits reconcile independently. No fixed-work timing, graph/DP6 behavior, task accuracy, ADK throughput, power/bandwidth or sustained MFU qualification. Original numerical and paired zero-loss quality gates remain unchanged.')
    write(HERE/'GPU_admission_decision_v309.json',decision)
    added = [HERE/'rejected_GPU_v303/enqueue_rejections.json', HERE/'GPU_recipe_derivation_v309.json',
        HERE/'prepare_GPU_v303.py', Path(__file__),entry,HERE/'CPU_job_v302.json',HERE/'argv_binding_CPU_v303.py',
        HERE/'argv_binding_CPU_v303.json',HERE/'GPU_admission_decision_v309.json',
        queue/'receipt.json',queue/'worker/report.json',queue/'worker/completion.json',
        HERE.parent/'mtp4_M32_composition_source_v296.json',HERE.parent/'close_MTP4_M32_v310.py']
    for arch in ('sm120','sm89'):
        job,spec = read(PRIOR/f'{arch}_job.json'),read(PRIOR/f'{arch}_spec.json')
        assert all(sha(Path(p))==digest for p,digest in job['source_sha256'].items())
        work = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017')/f'MTP4_M32_paired_{arch}_v309/work'
        assert not work.parent.exists()
        spec.update(work=str(work),container=f'e2b-MTP4-M32-paired-{arch}-v309')
        spec['source_sha256'].update(cpu['source_sha256'])
        spec['source_sha256'].update(binding['source_sha256'])
        spec['source_sha256'].update({str(p):sha(p) for p in added})
        spec_path = HERE/f'{arch}_spec_v309.json'
        write(spec_path,spec)
        job.update(label=f'adk-e2b-qat-MTP4-M32-paired-{arch}-20261018-v309',
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(entry),'--spec',str(spec_path),'--output','{output}'],
            decision=decision['decision']+' '+decision['cost']+' '+decision['contract'])
        job['source_sha256'].update({p:d for p,d in spec['source_sha256'].items() if Path(p).is_relative_to(ROOT)})
        assert all(Path(p).is_relative_to(ROOT) for p in job['source_sha256'])
        job['source_sha256'][str(spec_path)] = sha(spec_path)
        assert all(sha(Path(p))==digest for p,digest in job['source_sha256'].items())
        write(HERE/f'{arch}_job_v309.json',job)
        print(json.dumps(dict(label=job['label'],source_pins=len(job['source_sha256']),GPU=spec['gpu'],prepared=True)))
