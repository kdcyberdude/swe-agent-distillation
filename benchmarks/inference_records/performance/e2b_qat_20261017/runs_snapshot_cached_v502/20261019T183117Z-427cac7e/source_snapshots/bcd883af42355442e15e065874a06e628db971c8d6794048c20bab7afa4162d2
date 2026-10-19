"""Freeze cache-enabled serving only after every canonical native environment passes."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import socket

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/snapshot_cached_v500'
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_snapshot_cached_v502')


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    cpu=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b-all129-private-snapshot-cache-CPU-20261019-v499'
    receipt,completion=read(cpu/'receipt.json'),read(cpu/'worker/results/completion.json')
    assert receipt['exit_code']==0 and not receipt['timed_out'] and completion['passed']
    work=Path(completion['work']);admission=read(work/'compare/admission.json');source=work/'cache'
    assert sha(work/'compare/admission.json')==completion['admission_sha256']
    assert admission['passed'] and admission['canonical_inputs']==129 and admission['private_environments']==258
    assert admission['uid']==admission['gid']==0 and admission['cache_unchanged_after_all_mutations']
    assert sha(source/'manifest.json')==completion['manifest_sha256']
    prior=BASE/'preparation/loaded_setup_profile_v484';old_spec=read(prior/'run_spec_v486.json')
    old_job=read(prior/'job_v486.json')
    assert all(sha(p)==h for p,h in old_job['source_sha256'].items())
    PREP.mkdir();RUNTIME.mkdir();prepared=RUNTIME/'prepared';prepared.mkdir()
    for name,h in old_spec['prepared_sources_sha256'].items():
        original=prior/'prepared_sources'/name;assert sha(original)==h
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(original,target)
    helper=ROOT/'benchmarks/training_perf/inference_adk_snapshot_cache.py'
    shutil.copyfile(helper,prepared/helper.name)
    fork=prepared/'fork_worker.py';original=fork.read_text()
    before="    if len(list(Path('/proc/self/task').iterdir())) != 1 or 'torch' in sys.modules:\n"
    after=('    from inference_adk_snapshot_cache import install as install_snapshot_cache\n'
        '    install_snapshot_cache(Path("/native-snapshot-cache"), runtime.DATA, Path("/reproduction/selected-tasks.json"))\n'+before)
    assert original.count(before)==1;fork.write_text(original.replace(before,after))
    assert fork.read_text().replace(after,before)==original
    docker=prepared/'benchmark.py';original=docker.read_text()
    before="            *state, '--entrypoint', 'python3', IMAGE, '/reproduction/runtime.py', 'serve']"
    after="            '-v', f\"{c['native_snapshot_cache']}:/native-snapshot-cache:ro\",\n"+before
    assert original.count(before)==1;docker.write_text(original.replace(before,after))
    assert docker.read_text().replace(after,before)==original
    state=RUNTIME/'compaction_state';state.mkdir()
    initial=BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    shutil.copyfile(initial,state/'state.json')
    old_config=read(prepared/'run-config.json');config=copy.deepcopy(old_config)
    config.update(port=21502,compaction_state_dir=str(state),native_snapshot_cache=str(source))
    inverse=copy.deepcopy(config);inverse.pop('native_snapshot_cache')
    inverse.update({k:old_config[k] for k in ('port','compaction_state_dir')});assert inverse==old_config
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    for file in prepared.rglob('*.py'):ast.parse(file.read_text())
    hashes={name:sha(prepared/name) for name in [*old_spec['prepared_sources_sha256'],helper.name]}
    assert {n for n in old_spec['prepared_sources_sha256'] if hashes[n]!=old_spec['prepared_sources_sha256'][n]}=={'fork_worker.py','benchmark.py','run-config.json'}
    runner=ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py';original=runner.read_text()
    before='deadline = time.monotonic() + 45';after='deadline = time.monotonic() + 120'
    assert original.count(before)==1
    derived=PREP/'cache_fork_runner_v502.py';derived.write_text(original.replace(before,after))
    assert derived.read_text().replace(after,before)==original
    write(PREP/'host_runner_derivation.json',dict(original=str(runner),original_sha256=sha(runner),
        derived_sha256=sha(derived),exact_inverse=True,only_delta='Preload readiness45→120seconds',
        why='Actual full cache byte/metadata validation takes55.884seconds in CPU499. Retain verification and its cost. Original single-thread/no-Torch/CUDA checks, task/campaign clocks and outer1800second bound remain.'))
    for name,value in [('cache_admission_v499.json',admission),('cache_receipt_v499.json',receipt),
                       ('cache_manifest_v499.json',read(source/'manifest.json'))]:write(PREP/name,value)
    shutil.copytree(prepared,PREP/'prepared_sources')
    contract=dict(cost=dict(GPUs=list(range(6)),CPU_threads=26,queue_RAM_GiB=208,Docker_RAM_GiB=200,
        whole_job_seconds=1800,warmup_seconds=480,measurement_seconds=120,startup_disk_GiB=64,
        runtime_disk_GiB=16,parent_preload_ready_seconds=120),
        why='Loaded native extraction median7.54s dominates setup. Private copies pass18bracketed3input '
            'trials at3.521x geometric ratio; all129canonical native/candidate environments now pass asUID0/GID0. '
            'Actual loaded supply/useful FLOPs require a controlled model screen; standalone timing is insufficient.',
        policy='Same QAT/BF16/nativeMTP4/standard verifier/M32/local2D/guardedq5,DP6/API6/B128/P8192/.95KV/32K, '
            '26CPU/setup16/200GiB, original actor/tool/input/sampling/stops/caps and byte-exact14K initial state. '
            'Only validated read-only native input cache/private file copies, pre-fork validation, read-only '
            'binding, bounded parent readiness and fresh namespace change. Keep loaded stage observer.',
        gates='Actual frozen parent preload and two private async setup forks with cache hits/source hashes '
            'and single-thread/no-Torch parent before GPU admission. Preserve work/context/errors/hardware/'
            'energy/retention/per-GPU gates; no task-quality margin change or600second promotion.',
        limits='Single120second screen with full waits/tools/setup/grading. Native cache preparation/storage '
            'and verification cost remain visible. No inference arithmetic/precision/verifier change; '
            'full functional task quality and sustained>50% still unqualified.')
    write(PREP/'prospective_contract_v500.json',contract)
    node=next(n for n in ast.parse(docker.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='docker_command')
    ns=dict(Path=Path,IMAGE=old_spec['image']);exec(compile(ast.Module(body=[node],type_ignores=[]),'<frozen-docker>','exec'),ns)
    argv=ns['docker_command'](config|dict(submission_dir=str(prepared/'mini-swe-submission')),prepared,RUNTIME/'CPU_argv_only','unused-cache-v502')
    assert argv.count(str(source)+':/native-snapshot-cache:ro')==1
    assert argv[argv.index('--cpus')+1]=='26' and argv[argv.index('--memory')+1]=='200g'
    with socket.socket() as probe:probe.bind(('127.0.0.1',21502))
    write(PREP/'CPU_preparation_v500.json',dict(passed=True,fork_exact_inverse=True,Docker_exact_inverse=True,
        config_exact_inverse=True,initial_state_sha256=sha(initial),prepared_files=len(hashes),Docker_argv=argv,CPU_preload_pending=True))
    spec=copy.deepcopy(old_spec);spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,
        records=str(BASE/'runs_snapshot_cached_v502'),user_policy=contract['policy']+contract['limits'],
        snapshot_cache=dict(directory=str(source),manifest_sha256=completion['manifest_sha256'],
            admission=str(PREP/'cache_admission_v499.json'),admission_sha256=sha(PREP/'cache_admission_v499.json')),
        cache_fork_runner=str(derived),cache_fork_runner_sha256=sha(derived))
    write(PREP/'run_spec_v502.json',spec)
    paths=[Path(__file__),helper,ROOT/'benchmarks/training_perf/inference_adk_qat_snapshot_cached_adk.py',
        ROOT/'benchmarks/training_perf/inference_adk_cached_preload_witness.py',
        *[f for f in PREP.rglob('*') if f.is_file()]]
    pins={**old_job['source_sha256'],**{str(f):sha(f) for f in paths}}
    job=copy.deepcopy(old_job);job.update(label='adk-e2b-qat-private-snapshot-cache-20261019-v502',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_snapshot_cached_adk.py'),
            '--spec',str(PREP/'run_spec_v502.json'),'--output','{output}'],source_sha256=pins,
        decision=contract['why']+contract['policy']+contract['gates']+contract['limits'])
    write(PREP/'job_v502_preload_pending.json',job)
    plan_path=PREP/'CPU_plan_v501.json'
    plan=dict(plan=str(plan_path),work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/cached_preload_v501',
        prepared=str(prepared),prepared_sources_sha256=hashes,seed=config['native_pip_seed'],
        cache=str(source),cache_manifest_sha256=completion['manifest_sha256'],
        seed_manifest_sha256=old_spec['native_pip_seed_manifest_sha256'],
        observer_sha256=hashes['inference_adk_setup_stages.py'],
        native_runner_sha256=sha(prior/'agent_runner.py'),native_setup_sha256=sha(prior/'container_setup.py'),source_sha256=pins)
    write(plan_path,plan)
    witness=dict(label='e2b-cached-frozen-preload-CPU-20261019-v501',kind='cpu',gpus=[],cpu_threads=2,
        worker_threads=2,max_ram_gib=7,timeout_seconds=240,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_cached_preload_witness.py'),
            '--plan',str(plan_path),'--output','{output}/results'],
        source_sha256={**pins,str(plan_path):sha(plan_path)},
        decision='Actual new frozen cache-enabled pre-fork parent and two private async native setups, '
            'servingUID0/GID0, native source/seed/cache identity, all16stages/clean baseline trees/'
            'function restoration/cache hits/single-thread no-Torch parent. CPU2/7GiB/240s/no GPU/model/actor/grader. '
            'Required before full serving; only newly created root-fixture work/tmp dirs0777.')
    write(PREP/'CPU_job_v501.json',witness)
    print(json.dumps(dict(prepared=True,source_pins=len(pins),GPU_enqueued=False,preload_pending=True)))
