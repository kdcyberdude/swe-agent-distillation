"""Prepare an unprofiled ADK screen only after both mixed FULL witnesses pass."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CONTROL = HERE.parent/'native_uni_after_firmware_v190'
WITNESS = HERE.parent/'mixed_full_native_v226'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mixed_full_uni_v229')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    witnesses = read(WITNESS/'closed_audit.json')
    assert witnesses['passed'] and len(witnesses['per_architecture']) == 2
    for row in witnesses['per_architecture']:
        comparison = row['comparison']
        assert row['passed'] and row['exit_code'] == 0
        assert comparison['emitted_ID_and_stop_equality'] == [True]*5
        assert comparison['mixed_emitted_ID_and_stop_equality'] == [True]*3
        assert comparison['one_query_emitted_ID_and_stop_equality']
    job = read(CONTROL/'job.json')
    assert all(sha(Path(path)) == digest for path, digest in job['source_sha256'].items())
    for arch in ('sm120', 'sm89'):
        witness_job = read(WITNESS/f'{arch}_job.json')
        assert all(sha(Path(path)) == digest for path, digest in witness_job['source_sha256'].items())

    RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME/'prepared'
    shutil.copytree(CONTROL/'prepared_sources', prepared)
    state = RUNTIME/'compaction_state'
    state.mkdir()
    for target in (state/'state.json', HERE/'compaction_state_initial.json'):
        shutil.copyfile(CONTROL/'compaction_state_initial.json', target)
        assert sha(target) == sha(CONTROL/'compaction_state_initial.json')
    spec = read(CONTROL/'run_spec.json')
    modules = ['inference_adk_qat_graph_worker.py', 'inference_adk_qat_graph_dispatch.py',
        'inference_adk_qat_mixed_full.py', 'inference_adk_qat_mixed_full_worker.py']
    for name in modules:
        source = ROOT/'benchmarks/training_perf'/name
        shutil.copyfile(source, prepared/name)
        spec['prepared_sources_sha256'][name] = sha(source)
    config_path = prepared/'run-config.json'
    config = read(config_path)
    original = read(CONTROL/'prepared_sources/run-config.json')
    flags = config['vllm_extra_args']
    extension_index = flags.index('--worker-extension-cls')+1
    assert flags[extension_index] == 'inference_adk_qat_local2d.Local2DWorkerExtension'
    flags[extension_index] = 'inference_adk_qat_mixed_full_worker.MixedFullWorkerExtension'
    config.update(port=20929, compaction_state_dir=str(state))
    restored = dict(config, port=original['port'], compaction_state_dir=original['compaction_state_dir'],
        vllm_extra_args=list(flags))
    restored['vllm_extra_args'][extension_index] = original['vllm_extra_args'][extension_index]
    assert restored == original
    config_path.write_text(json.dumps(config, indent=2)+'\n')
    spec.update(prepared=str(prepared), records=str(BASE/'runs_mixed_full_uni_v229'))
    spec['prepared_sources_sha256']['run-config.json'] = sha(config_path)
    spec['user_policy'] = ('V190 native QAT/BF16/local2D/uni/V2/async DP6/API6/B128/P8192/setup8, '
        'original tools and sampling,32K/adaptive compaction with exact initial learned16K bytes. '
        'Change only the pinned worker extension to add native general FULL captures for mixed batches, '
        'retaining all original PW captures, uniform graph priority and query-length attention paths. '
        '480s warmup plus120s unprofiled measurement,24CPU/188GiB Docker/208GiB queue,1800s deadline. '
        'No attention/GEMM/precision or sampling change, no task-quality or sustained50% qualification.')
    write(HERE/'run_spec.json', spec)
    shutil.copytree(prepared, HERE/'prepared_sources')
    write(HERE/'admission_decision.json', dict(scope=spec['user_policy'],
        cost='Exclusive physical GPUs0–5 only;24CPU/208GiB queue and188GiB Docker,1800s whole-job bound.',
        decision='Corrected CUDA profile finds large CPU pre-API gaps. Test a native graph extension after '
            'both architectures pass all nine exact-output cases and actual FULL-replay guards.',
        cheaper_evidence='CPU/native-selector checks and short single-GPU model witnesses cannot measure '
            'DP6/HTTP/tool/compaction, memory, communication or synchronization costs. Reuse V190 control.',
        quality='The narrow output witnesses are not task-accuracy evidence. Historical rejected outputs '
            'and the zero-loss non-inferiority protocol remain binding. No quality promotion or margin change.',
        witnesses=witnesses))
    job.update(label='adk-e2b-qat-mixed-full-uni-setup8-b128-w480-m120-20261018-v229',
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py'),
            '--spec', str(HERE/'run_spec.json'), '--output', '{output}'], decision=spec['user_policy'])
    added = [Path(__file__), HERE/'run_spec.json', HERE/'admission_decision.json',
        HERE/'compaction_state_initial.json', WITNESS/'closed_audit.json',
        *[ROOT/'benchmarks/training_perf'/name for name in modules],
        *[p for p in (HERE/'prepared_sources').rglob('*') if p.is_file()]]
    job['source_sha256'].update({str(path): sha(path) for path in added})
    write(HERE/'job.json', job)
    print(job['label'], len(job['source_sha256']))
