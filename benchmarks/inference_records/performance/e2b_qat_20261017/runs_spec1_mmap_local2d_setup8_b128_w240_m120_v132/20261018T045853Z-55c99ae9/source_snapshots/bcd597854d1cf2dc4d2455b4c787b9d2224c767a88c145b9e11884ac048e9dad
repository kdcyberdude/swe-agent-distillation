"""Freeze a short native GPU-ngram ADK screen after the accounting witness."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/spec_mmap_local2d_setup8_b128_w240_m120_v115'
ARTIFACT = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_spec_mmap_local2d_setup8_b128_w240_m120_v115')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def prepare():
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    from gpu_queue import validate
    prior = BASE / 'preparation/mmap_ledger_local2d_setup8_w240_m120_v101'
    spec, job = [json.loads((prior / name).read_text()) for name in ['run_spec.json', 'job.json']]
    witness = json.loads((BASE / 'runs_spec_positions_witness_v110/closed_audit.json').read_text())
    assert witness['passed'] and witness['reconciliation']['original_cache_and_emitted_tokens_independently_reconciled']
    assert '60 passed' in (BASE / 'preparation/spec_ADK_v115_CPU.txt').read_text()
    worker = ROOT / 'benchmarks/training_perf/inference_adk_qat_run.py'
    archived = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / job['label'] / 'sources'
    before = (archived / job['source_sha256'][str(worker)]).read_text()
    old = "            settings['step_observer_source_sha256'] = spec['prepared_sources_sha256']['inference_adk_qat_scheduler.py']"
    new = "            observer = spec.get('step_observer_source', 'inference_adk_qat_scheduler.py')\n            settings['step_observer_source_sha256'] = spec['prepared_sources_sha256'][observer]"
    assert before.count(old) == 1 and worker.read_text() == before.replace(old, new)
    assert all(Path(path) == worker or sha(path) == digest for path, digest in job['source_sha256'].items())
    PREP.mkdir(exist_ok=False)
    ARTIFACT.mkdir(exist_ok=False)
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared']) / name
        assert sha(source) == digest
        target = ARTIFACT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    extra = ['inference_adk_qat_spec_scheduler.py', 'inference_adk_qat_spec_mmap_scheduler.py']
    for name in extra:
        shutil.copyfile(ROOT / 'benchmarks/training_perf' / name, ARTIFACT / name)
    config = json.loads((ARTIFACT / 'run-config.json').read_text())
    config['port'] = 20715
    flags = config['vllm_extra_args']
    index = flags.index('--scheduler-cls') + 1
    assert flags[index] == 'inference_adk_qat_mmap_scheduler.MmapObservedScheduler'
    flags[index] = 'inference_adk_qat_spec_mmap_scheduler.MmapSpecObservedScheduler'
    flags += ['--speculative-config', json.dumps(dict(method='ngram_gpu', num_speculative_tokens=4,
        prompt_lookup_min=2, prompt_lookup_max=5)), '--per-request-spec-decode-metrics', 'summary']
    assert (config['cpu_threads'], config['memory_gib'], config['workspace_setup_slots']) == (24, 188, 8)
    assert config['minutes'] == 6 and '--profiler-config' not in flags
    write(ARTIFACT / 'run-config.json', config)
    names = [*spec['prepared_sources_sha256'], *extra]
    spec.update(prepared=str(ARTIFACT), records=str(BASE / 'runs_spec_mmap_local2d_setup8_b128_w240_m120_v115'),
        step_observer_source='inference_adk_qat_spec_scheduler.py',
        prepared_sources_sha256={name: sha(ARTIFACT / name) for name in names},
        user_policy='Original QAT/BF16/32K/local2D-global-native/setup8/B128x6/API6/P8192, persistent adaptive '
        'compaction (currently16K), original sampling and tools. Add native GPU-ngram4, with native V1 fallback; '
        'observe committed post-stop useful positions through preallocated mmap storage. No new draft model, '
        'precision change, skipped-prefill accounting or quality claim. Explicitly pin selected observer source.')
    write(PREP / 'run_spec.json', spec)
    decision = dict(reason='V110 reconciles four native greedy/eager requests,148 emitted tokens and actual '
        'prefix hits; V101 closes clean at18.5282-18.5447% useful MFU with80 summaries and no context/task '
        'errors. Native SamplingParams rejects unsupported min_p/logit_bias. Test real HTTP/sampling/CUDAgraphs '
        'and six-board throughput before any speculation promotion.',
        cost='All physicalGPUs0-5/exclude6;24CPU/188GiB container/208GiB queue;240s warm-up+120s measured, '
        '1200s outer. Existing queue owners keep priority; original QAT,inputs,compiler seed retained.',
        checks=['Verify native V1 fallback, all6 observer headers and selected source hash',
                'Exclude rejected drafts, unused stop tails, padding, cache hits, stale/cancelled work',
                'Inspect task/context errors, compaction, native acceptance, useful MFU, prefill/generated '
                'and completed-call rates, CPU/I/O, power/energy, DRAM/PCIe',
                'Short provisional screen only; no600s milestone or aggregate accuracy qualification'])
    write(PREP / 'admission_decision.json', decision)
    for name in names:
        target = PREP / 'prepared_sources' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ARTIFACT / name, target)
    paths = [Path(p) for p in job['source_sha256']] + [Path(__file__), PREP / 'run_spec.json',
        PREP / 'admission_decision.json', ROOT / 'benchmarks/training_perf' / extra[0],
        ROOT / 'benchmarks/training_perf' / extra[1], BASE / 'runs_spec_positions_witness_v110/closed_audit.json',
        BASE / 'preparation/spec_ADK_v115_CPU.txt', BASE / 'preparation/native_sampling_contract_v114.json']
    paths += [p for p in (PREP / 'prepared_sources').rglob('*') if p.is_file()]
    job.update(label='adk-e2b-qat-spec-mmap-local2d-setup8-b128-w240-m120-20261018-v115',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(ROOT / 'benchmarks/training_perf/inference_adk_qat_fork_run.py'),
            '--spec', str(PREP / 'run_spec.json'), '--output', '{output}'],
        source_sha256={str(path): sha(path) for path in paths},
        decision=decision['reason'] + ' ' + decision['cost'])
    validate(job)
    write(PREP / 'job.json', job)
    print(json.dumps(dict(preparation=str(PREP), pins=len(job['source_sha256']), label=job['label'])))


if __name__ == '__main__':
    prepare()
