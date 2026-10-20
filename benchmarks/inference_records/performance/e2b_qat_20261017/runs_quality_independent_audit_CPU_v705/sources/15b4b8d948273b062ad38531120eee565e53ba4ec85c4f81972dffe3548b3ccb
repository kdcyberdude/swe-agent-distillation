"""Freeze original-input native four-draft MTP runtime/accounting witnesses."""
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PREP = HERE.parent
OLD = PREP/'mtp_committed_positions_v255'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp4_native_v279')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    baseline = read(OLD/'closed_audit.json')
    assert baseline['committed_positions_qualified']
    green = read(HERE/'GREEN2.json')
    assert green['exit_code'] == 0 and '84 passed' in (HERE/'GREEN2.stdout').read_text()
    assert all(sha(Path(p)) == digest for p,digest in green['source_sha256'].items())
    binding = read(HERE/'argv_binding_CPU.json')
    assert binding['passed'] and len(binding['actual_argv_replays']) == 2
    assert binding['entrypoint_binding'][0]['kwargs'] == dict(draft_tokens=4)
    assert all(sha(Path(p)) == digest for p,digest in binding['source_sha256'].items())
    original = read(OLD/'sm120_spec.json')
    old_job = read(OLD/'sm120_job.json')
    archived = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/old_job['label']/'sources'
    unchanged = {}
    for name in ('inference_adk_qat_spec_scheduler.py','inference_adk_flops.py','inference_adk_qat_mmap_scheduler.py'):
        path = ROOT/'benchmarks/training_perf'/name
        assert sha(path) == original['source_sha256'][str(path)]
        unchanged[str(path)] = sha(path)
    reviews = []
    before = read(HERE/'RED.json')['source_sha256']
    for name,digest in before.items():
        old_source = archived/digest
        assert sha(old_source) == digest
        current = Path(name)
        reviews.append(dict(source=name, previous_sha256=digest, current_sha256=sha(current),
            diff=''.join(difflib.unified_diff(old_source.read_text().splitlines(True),
                current.read_text().splitlines(True),fromfile='V255_MTP2',tofile='explicit_MTP2_MTP4'))))
    write(HERE/'source_change_review.json', dict(shared_arithmetic_storage_unchanged=unchanged,
        changes=reviews, scope='Add explicit MTP4 class/config/header/witness binding while retaining the MTP2 default. '
            'Committed-position hooks, canonical FLOP arithmetic and mmap storage bytes are unchanged. '
            'All84 CPU fixtures pass; real engine/CUDA execution remains unproven.'))
    contract = dict(
        decision='Qualify actual native MTP4/V2/standard-verifier runtime and committed target accounting before a new ADK performance screen.',
        motivation='The audited MTP2 ADK screen exercises the assistant/verifier on all six ranks. Four drafts may reduce '
            'target invocations and change target batch efficiency, but add four-layer assistant passes. Acceptance counters '
            'do not choose the faster depth; any speed, energy or MFU gain needs a fresh full-wall ADK comparison.',
        changes='Only native speculative depth2->4 plus explicit matching observer/witness guards. Original target QAT/BF16, '
            'verified BF16 assistant and target KV/embedding sharing, local2D, V2/uni/async,12seq/P8192/eager,32K ceiling, '
            'five original cold/cached128/1/2/17/128 requests and sampling remain fixed.',
        cost=dict(jobs=2,physical_GPUs=[0,2],CPU_per_job=4,host_RAM_GiB=24,container_RAM_GiB=22,
            whole_job_seconds=420,worker_seconds=380,cleanup_seconds=20,GPU6_excluded=True),
        cheaper_evidence='Eleven new tests fail before implementation. An initial full-suite fixture accepted all drafts and '
            'did not exercise rejection correction; its failure/source are retained. Corrected84-test CPU suite passes, '
            'including acceptance0–4, cache/chunks, asynchronous rejected work and EOS. Fixtures cannot prove real native '
            'four-draft CUDA/runtime/cache/stop behavior.',
        qualification='All five native request IDs and actual emitted/cache/prompt counts must independently reconcile '
            'with final cursor=prompt+generated-1 and per-request/aggregate canonical target FLOPs. Native proposal/standard '
            'verification and actual four-draft config are required. Drafter/rejected/unused slots earn no useful target '
            'FLOPs; all elapsed work remains in later wall-time measurements.',
        retention='Keep every terminal outcome, partial response, raw128MiB MAP, active bytes and source snapshot. '
            'No input/model/cache cleanup, task-accuracy, graph, DP6, performance, power/bandwidth or MFU qualification.',
        prerequisite_sha256={str(p):sha(p) for p in (OLD/'closed_audit.json',
            PREP/'mtp_uni_w480_m120_v253/closed_audit.json',HERE/'GREEN2.json')})
    write(HERE/'prospective_contract.json', contract)
    pins = dict(original['source_sha256'])
    pins.update(green['source_sha256'])
    additions = [Path(__file__),HERE/'source_change_review.json',HERE/'prospective_contract.json',OLD/'closed_audit.json']
    additions += [HERE/name for name in ('RED.json','RED.stdout','RED.stderr','GREEN.json','GREEN.stdout','GREEN.stderr',
        'GREEN2.json','GREEN2.stdout','GREEN2.stderr','initial_pipeline_fixture.py','initial_full_regression_failure.json',
        'argv_binding_CPU.py','argv_binding_CPU.json')]
    pins.update({str(p):sha(p) for p in additions})
    for path,digest in pins.items():
        if Path(path).is_relative_to(ROOT):
            assert sha(Path(path)) == digest
    RUNTIME.mkdir(exist_ok=False)
    for gpu,arch in ((0,'sm120'),(2,'sm89')):
        spec = dict(gpu=gpu,model=original['model'],capture=original['capture'],reference=original['reference'],
            work=str(RUNTIME/f'work_{arch}'),container=f'gemma-qat-mtp4-positions-{arch}-v279',source_sha256=pins)
        spec_path = HERE/f'{arch}_spec.json'
        write(spec_path,spec)
        local = {p:digest for p,digest in pins.items() if Path(p).is_relative_to(ROOT)}
        local[str(spec_path)] = sha(spec_path)
        job = dict(label=f'adk-e2b-qat-MTP4-committed-positions-{arch}-20261018-v279',kind='diagnostic',
            gpus=[gpu],cpu_threads=4,worker_threads=4,max_ram_gib=24,timeout_seconds=420,
            max_gpu_memory_mib={str(gpu):30500 if gpu==0 else 23500},
            command=[str(ROOT/'benchmarks/.venv/bin/python'),
                str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp4_positions_witness.py'),
                '--spec',str(spec_path),'--output','{output}'],source_sha256=local,
            decision=contract['decision']+' '+contract['retention'])
        write(HERE/f'{arch}_job.json',job)
        print(json.dumps(dict(label=job['label'],source_pins=len(local))))
