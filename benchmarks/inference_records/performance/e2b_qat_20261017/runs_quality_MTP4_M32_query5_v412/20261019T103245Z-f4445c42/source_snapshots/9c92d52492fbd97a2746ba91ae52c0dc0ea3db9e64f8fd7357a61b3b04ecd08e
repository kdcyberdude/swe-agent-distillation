"""Prepare MTP4 ADK only after both real four-draft accounting witnesses pass."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CONTROL = HERE.parent/'mtp_uni_w480_m120_v253'
WITNESS = HERE.parent/'mtp4_native_v279'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp4_uni_v281')
PORT = 20981


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


if __name__ == '__main__':
    witnesses = read(WITNESS/'closed_audit.json')
    assert witnesses['committed_positions_qualified'] and len(witnesses['per_architecture']) == 2
    assert {r['architecture'] for r in witnesses['per_architecture']} == {'sm120','sm89'}
    for row in witnesses['per_architecture']:
        assert row['committed_positions_qualified'] and row['exit_code'] == 0
        assert row['native_runtime']['drafts'] == 4
        assert row['fresh_reconciliation']['completed_requests'] == 5
        assert row['fresh_reconciliation']['original_cache_and_emitted_tokens_independently_reconciled']
    baseline = read(CONTROL/'closed_audit.json')
    assert baseline['valid_short_screen'] and baseline['native_speculation_counter_evidence']['all_six_ranks_exercised']
    cpu = read(HERE/'GREEN.json')
    assert cpu['exit_code'] == 0 and '14 passed' in (HERE/'GREEN.stdout').read_text()
    assert all(sha(Path(p)) == digest for p,digest in cpu['source_sha256'].items())
    job = read(CONTROL/'job.json')
    reviewed = dict(cpu['source_sha256'])
    witness_sources = {}
    for arch in ('sm120','sm89'):
        manifest = read(WITNESS/f'{arch}_job.json')
        assert all(sha(Path(p)) == digest for p,digest in manifest['source_sha256'].items())
        witness_sources.update(manifest['source_sha256'])
    observer = ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_scheduler.py'
    reviewed[str(observer)] = witness_sources[str(observer)]
    assert all(sha(Path(p)) == reviewed.get(p,digest) for p,digest in job['source_sha256'].items())
    RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME/'prepared'
    shutil.copytree(CONTROL/'prepared_sources',prepared)
    assert sha(prepared/'benchmark.py') == read(CONTROL/'pre_admission_CPU.json')['benchmark_sha256']
    state = RUNTIME/'compaction_state'
    state.mkdir()
    for target in (state/'state.json',HERE/'compaction_state_initial.json'):
        shutil.copyfile(CONTROL/'compaction_state_initial.json',target)
        assert sha(target) == sha(CONTROL/'compaction_state_initial.json')
    shutil.copyfile(observer,prepared/observer.name)
    original = read(CONTROL/'prepared_sources/run-config.json')
    config = copy.deepcopy(original)
    flags = config['vllm_extra_args']
    scheduler_index = flags.index('--scheduler-cls')+1
    speculation_index = flags.index('--speculative-config')+1
    assert flags[scheduler_index] == 'inference_adk_qat_mtp_scheduler.MtpObservedScheduler'
    expected = dict(method='mtp',model='/assistant',num_speculative_tokens=2,
        quantization=None,rejection_sample_method='standard')
    assert json.loads(flags[speculation_index]) == expected
    flags[scheduler_index] = 'inference_adk_qat_mtp_scheduler.Mtp4ObservedScheduler'
    flags[speculation_index] = json.dumps(expected|dict(num_speculative_tokens=4))
    config.update(port=PORT,compaction_state_dir=str(state))
    restored = copy.deepcopy(config)
    restored.update(port=original['port'],compaction_state_dir=original['compaction_state_dir'])
    for index in (scheduler_index,speculation_index):
        restored['vllm_extra_args'][index] = original['vllm_extra_args'][index]
    assert restored == original
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    spec = read(CONTROL/'run_spec.json')
    assert spec['warmup_seconds'] == 480 and spec['measurement_seconds'] == 120 and not spec['kernel_profile']
    spec.update(prepared=str(prepared),records=str(BASE/'runs_mtp4_uni_v281'),
        mtp_committed_witness=str(WITNESS/'closed_audit.json'),
        mtp_committed_witness_sha256=sha(WITNESS/'closed_audit.json'))
    for name in ('run-config.json',observer.name):
        spec['prepared_sources_sha256'][name] = sha(prepared/name)
    spec['user_policy'] = ('Original unprofiled V253 QAT/BF16/local2D/V2/uni/async DP6/API6/B128/P8192/setup8, '
        'actor tools/sampling,32K/adaptive compaction and exact initial16K state. Change only native MTP2->MTP4 '
        'and its explicitly matching qualified observer; verified BF16 assistant, standard verification and '
        'all target/draft precision/KV/embedding sharing remain unchanged.480s warmup+120s measurement; '
        '24CPU/188GiB Docker/208GiB queue RAM/1800s whole-job bound; exclusive GPUs0–5, no GPU6. '
        'All elapsed assistant/rejected/scheduling costs stay in wall/energy; only committed target work '
        'earns useful FLOPs. Dynamic trajectories do not establish a causal speedup; no task-quality, '
        'zero-loss non-inferiority, sustained600s/all-ten-minute or >50% qualification from this screen.')
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    from inference_adk_qat_mtp_adk import validate_inputs
    validate_inputs(spec,draft_tokens=4)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',PORT))
    write(HERE/'pre_admission_CPU.json',dict(passed=True,native_MTP4_witness_and_assistant_validated=True,
        port=PORT,port_bind_close_passed=True,configuration_identity_except_depth_ledger_namespace=True,
        benchmark_sha256=sha(prepared/'benchmark.py'),reused_unchanged_Docker_argv_assembly_proof_sha256=sha(CONTROL/'pre_admission_CPU.json'),
        scope='Actual new assistant/witness/config validation and local bind/close. Docker assembly source is byte-identical '
            'to the previously replayed V253 source; resource/mount settings are unchanged. No new Docker process, GPU or model startup.'))
    write(HERE/'run_spec.json',spec)
    shutil.copytree(prepared,HERE/'prepared_sources')
    write(HERE/'admission_decision.json',dict(scope=spec['user_policy'],witnesses=witnesses,
        cost='One exclusive GPUs0–5 performance screen,24CPU/208GiB queue/188GiB Docker,1800s whole-job cap.',
        decision='Measure whether four native drafts improve actual committed-work ADK throughput. Reuse the qualified '
            'unprofiled V253 short-screen baseline; no repeat control or Torch/Nsight profiling.',
        cheaper_evidence='84 accounting/runtime fixtures,14 launcher guards, actual native MTP4 witnesses on both architectures '
            'and independent response/FLOP reconciliation cannot establish loaded graph/HTTP/tool/compaction speed, '
            'memory, power/bandwidth or synchronization costs. A bounded actual ADK window is necessary.',
        quality='Existing paired zero-loss population protocol remains unchanged. Native standard verification and accounting '
            'alone do not qualify finite-precision task accuracy. No loss margin or promotion.'))
    job.update(label='adk-e2b-qat-MTP4-uni-setup8-b128-w480-m120-20261018-v281',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp4_adk.py'),
            '--spec',str(HERE/'run_spec.json'),'--output','{output}'],decision=spec['user_policy'])
    job['source_sha256'].update(reviewed)
    job['source_sha256'].update(witness_sources)
    added = [Path(__file__),HERE/'run_spec.json',HERE/'admission_decision.json',HERE/'pre_admission_CPU.json',
        HERE/'compaction_state_initial.json',CONTROL/'closed_audit.json',CONTROL/'pre_admission_CPU.json',
        WITNESS/'closed_audit.json',*[HERE/name for name in ('RED.json','RED.stdout','RED.stderr','GREEN.json','GREEN.stdout','GREEN.stderr')],
        *[p for p in (HERE/'prepared_sources').rglob('*') if p.is_file()]]
    job['source_sha256'].update({str(p):sha(p) for p in added})
    assert all(sha(Path(p)) == digest for p,digest in job['source_sha256'].items())
    write(HERE/'job.json',job)
    print(json.dumps(dict(label=job['label'],source_pins=len(job['source_sha256']))))
