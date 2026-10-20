"""Prepare a short ADK comparison of syscall-observed ledger journal stalls."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/mmap_ledger_local2d_setup8_w240_m120_v101'
ARTIFACT = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mmap_ledger_local2d_setup8_w240_m120_v101')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def prepare():
    sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
    from gpu_queue import validate
    prior = BASE/'preparation/local2d_setup8_b128_w240_m120_v87'
    spec, job = [json.loads((prior/name).read_text()) for name in ['run_spec.json', 'job.json']]
    assert '6 passed' in (BASE/'preparation/mmap_ledger_v100_CPU.txt').read_text()
    assert all(sha(path) == digest for path, digest in job['source_sha256'].items())
    PREP.mkdir(exist_ok=False)
    ARTIFACT.mkdir(exist_ok=False)
    old = Path(spec['prepared'])
    for name, digest in spec['prepared_sources_sha256'].items():
        assert sha(old/name) == digest
        target = ARTIFACT/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old/name, target)
    name = 'inference_adk_qat_mmap_scheduler.py'
    shutil.copyfile(ROOT/'benchmarks/training_perf'/name, ARTIFACT/name)
    config = json.loads((ARTIFACT/'run-config.json').read_text())
    config['port'] = 20701
    flags = config['vllm_extra_args']
    index = flags.index('--scheduler-cls')+1
    assert flags[index] == 'inference_adk_qat_scheduler.ObservedScheduler'
    flags[index] = 'inference_adk_qat_mmap_scheduler.MmapObservedScheduler'
    assert (config['cpu_threads'], config['memory_gib'], config['workspace_setup_slots']) == (24, 188, 8)
    assert config['minutes'] == 6 and '--profiler-config' not in flags
    write(ARTIFACT/'run-config.json', config)
    names = [*spec['prepared_sources_sha256'], name]
    spec.update(prepared=str(ARTIFACT), records=str(BASE/'runs_mmap_ledger_local2d_setup8_w240_m120_v101'),
        prepared_sources_sha256={name: sha(ARTIFACT/name) for name in names},
        user_policy='Original V87 local2D/setup8/B128x6/API6/P8192/QAT/BF16/32K/adaptive17K/sampling, '
        '240warm+120 measured. Only observer storage changes: preallocate128MiB per rank with valid '
        'zero-interval JSONL padding, then write complete records through MAP_SHARED. Original native '
        'query/heads/FLOP observer, global attention, model, caps, sampling, tools and all hardware '
        'observations stay unchanged. No userspace buffer or log truncation. No quality/sustained qualification.')
    write(PREP/'run_spec.json', spec)
    plan = dict(reason='V98 observes41 D-state samples during V91 warm-up:32 writes to original rank0/1 '
        'step-work JSONL and9 writes to native server log; journal waits identify specific critical-path '
        'write calls. This establishes observed stalls, not their whole-window cost or a speedup.',
        intervention='Change only step-work file storage through a subclass of the original observer. '
        'Preallocated MAP_SHARED extents avoid per-step write/file-extension syscalls. Native server '
        'logging remains unchanged. Original metadata, every JSON record and zero-work padding stay '
        'readable by the existing six-rank reader. Capacity exhaustion raises instead of dropping work.',
        CPU='Six CPU cases pass, including independent legacy-reader totals, multi-slot records, '
        'SIGKILL recovery without flush/close, visible capacity failure and malformed-record guards. '
        'Initial too-small Unicode test fixture failure is retained in v99; fixture capacity corrected.',
        cost_bound='ExclusiveGPUs0-5/exclude6;24CPU/188GiB container/208GiB queue;240warm+120 measured '
        '/1200s outer;128MiB preallocated per rank,768MiB total onAlex. No competing experiment. '
        'Await existing owners; original QAT weights/cache seed/input bytes preserved.',
        decision='Compare useful MFU, prefill/sampled/completed rates, energy and DRAM/PCIe with V87 '
        'and closed V91; inspect errors, compaction and CPU/I/O. Dynamic trajectories limit causal '
        'speedup claims. Only a promising clean short result warrants a600s follow-up. Not a50% claim.')
    write(PREP/'admission_decision.json', plan)
    for name in names:
        target = PREP/'prepared_sources'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ARTIFACT/name, target)
    paths = [Path(p) for p in job['source_sha256']] + [Path(__file__), PREP/'run_spec.json',
        PREP/'admission_decision.json', ROOT/'benchmarks/training_perf/inference_adk_qat_mmap_scheduler.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_qat_mmap_scheduler.py',
        BASE/'preparation/mmap_ledger_v99_CPU.txt', BASE/'preparation/mmap_ledger_v100_CPU.txt',
        BASE/'preparation/serving_syscall_witness_v98_input.json',
        BASE/'preparation/serving_syscall_witness_v98.jsonl']
    paths += [p for p in (PREP/'prepared_sources').rglob('*') if p.is_file()]
    job.update(label='adk-e2b-qat-mmap-ledger-local2d-setup8-b128-w240-m120-20261018-v101',
        timeout_seconds=1200, command=[str(ROOT/'benchmarks/.venv/bin/python'),
            str(ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py'),
            '--spec', str(PREP/'run_spec.json'), '--output', '{output}'],
        source_sha256={str(path): sha(path) for path in paths},
        decision=plan['reason']+' '+plan['cost_bound']+' '+plan['decision'])
    validate(job)
    write(PREP/'job.json', job)
    print(json.dumps(dict(preparation=str(PREP), pins=len(job['source_sha256']), label=job['label'])))


if __name__ == '__main__':
    prepare()
