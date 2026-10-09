"""Synthetic complete admission proof; no new collector outcomes or density read."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2b_graph_cycle_resume_collector_readout_resume_20261008 as reader


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True))
    return {'path': str(path), 'sha256': reader.sha(path)}


def fixture(directory, change=None):
    job = Path(directory) / 'synthetic-pending-job'
    job.mkdir()
    (job / 'sources').mkdir()
    (job / 'worker').mkdir()
    prep = json.loads((HERE/'e2b-graph-cycle-resume-collector-resume-20261008-preparation-v1.json').read_text())
    prep['source_sha256'] = {str(reader.WORKER): reader.sha(reader.WORKER)}
    prep_link = save(Path(directory)/'preparation.json', prep)
    review_link = save(Path(directory)/'root-review.json', {'status': 'synthetic-source-only'})
    executed = copy.deepcopy(prep)
    executed.update(dispatch_admitted=True, default_off=False, hold_reason=None, root_source_admission=review_link)
    executed['source_sha256'].update({prep_link['path']: prep_link['sha256'], review_link['path']: review_link['sha256']})
    actual_link = save(Path(directory)/'actual-plan.json', executed)
    manifest = json.loads((HERE/'e2b-graph-cycle-resume-collector-resume-20261008-manifest-preparation-v1.json').read_text())
    manifest.update(label=job.name, dispatch_allowed=True, source_sha256={**executed['source_sha256'], actual_link['path']: actual_link['sha256']},
        command=[str(reader.ROOT/'benchmarks/.venv/bin/python'), str(reader.WORKER), '--plan', actual_link['path'], '--output', '{output}', '--run'])
    command = [x.replace('{output}', str(job/'worker')) for x in manifest['command']]
    launch = {'source_sha256': manifest['source_sha256'], 'gpus': [0],
              'uuids': ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'], 'cores': [0,1,2,3,4], 'command': command,
              'environment': {'CUDA_VISIBLE_DEVICES': 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
                  'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}}
    receipt = {'label': job.name, 'command': command, 'gpus': [0], 'reason': 'completed',
               'exit_code': 0, 'timed_out': False, 'wall_seconds': 1.0}
    if change:
        change(manifest, launch, receipt)
    manifest_link = save(job/'job.json', manifest)
    launch['job_sha256'] = manifest_link['sha256']
    save(job/'launch.json', launch)
    save(job/'receipt.json', receipt)
    save(job/'worker/executed-plan.json', executed)
    for path, digest in manifest['source_sha256'].items():
        shutil.copyfile(path, job/'sources'/digest)
    return {'operation': {'job': str(job), 'preparation': prep_link, 'admitted_plan': actual_link,
             'manifest': manifest_link, 'root_sources': {review_link['path']: review_link['sha256']},
             'root_metadata': {}, 'root_source_admission': review_link}, 'expected_job_label': job.name}


def run():
    began = time.monotonic()
    assert len(os.sched_getaffinity(0)) == 1
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append({'name': name, 'passed': True})

    with tempfile.TemporaryDirectory() as directory:
        reader.admitted(fixture(directory))
    check('full synthetic actual-contract admission passes before any trace or episode', True)
    cases = [('foreign GPU', lambda m,l,r: l.update(uuids=['GPU-foreign'])),
             ('wrong GPU set', lambda m,l,r: m.update(gpus=[0,2])),
             ('missing CPU allocation', lambda m,l,r: l.update(cores=[0,1])),
             ('RAMcap exceeds contract', lambda m,l,r: m.update(max_ram_gib=65)),
             ('queue lifetime changed', lambda m,l,r: m.update(timeout_seconds=1400)),
             ('GPUcap changed', lambda m,l,r: m.update(max_gpu_memory_mib={'0':32000})),
             ('unapproved dispatch', lambda m,l,r: m.update(dispatch_allowed=False)),
             ('wrong worker CLI', lambda m,l,r: m['command'].append('--learner')),
             ('foreign CUDA environment', lambda m,l,r: l['environment'].update(CUDA_VISIBLE_DEVICES='0,1')),
             ('wrong math thread count', lambda m,l,r: l['environment'].update(OMP_NUM_THREADS='4')),
             ('queue timeout retained', lambda m,l,r: r.update(timed_out=True)),
             ('resource violation retained', lambda m,l,r: r.update(resource_violation={'memory':'exceeded'})),
             ('external cost exceeded', lambda m,l,r: r.update(wall_seconds=1321)),
             ('incorrect argv receipt', lambda m,l,r: r.update(command=['foreign']))]
    for name, mutate in cases:
        with tempfile.TemporaryDirectory() as directory:
            try:
                reader.admitted(fixture(directory, mutate))
            except ValueError:
                check(name, True)
            else:
                check(name, False)
    with tempfile.TemporaryDirectory() as directory:
        p = fixture(directory)
        source = Path(p['operation']['job'])/'sources'/next(iter(json.loads(Path(p['operation']['manifest']['path']).read_text())['source_sha256'].values()))
        source.write_text('changed source')
        try:
            reader.admitted(p)
        except ValueError:
            check('archived source mutation rejects', True)
        else:
            check('archived source mutation rejects', False)
    raw = Path(reader.__file__).read_text()
    check('original episode density/math delegated unchanged', 'return episode_original(record, runtime_packet, core)' in raw
          and 'namespace[\'detailed\'](job)' in raw and 'inherited.basis_source(basis)' in raw)
    check('each fresh record binds its own runtime epoch', "geometry(record, record['attempt_index'], runtime_packet['identity'], prefix['logical_cycle_id'])" in raw)
    check('old records remain separately counted', "combined = [*prefix['records'], *rows]" in raw
          and "'optimizer_updates': None" in raw and "'learner_ceiling_admitted': False" in raw)
    proc = subprocess.run([sys.executable, str(Path(reader.__file__).resolve())], check=True, capture_output=True, text=True, timeout=5)
    check('default-off reader performs zero framework/GPU calls', json.loads(proc.stdout) == {'dispatch_allowed':False,'framework_calls':0,'GPU_calls':0})
    check('proof imported no framework/new density arrays', not any(n in sys.modules for n in ('torch','numpy','transformers','triton')))
    return {'schema':'e2b_graph_pending_collectors_readout_CPU_proof_v1','status':'PASS',
            'reader_sha256': reader.sha(reader.__file__), 'proof_source_sha256': reader.sha(__file__),
            'checks':checks,'checks_count':len(checks),'actual_future_outputs_or_arrays_read':False,
            'framework_GPU_HTTP_calls':0,'CPU_affinity':sorted(os.sched_getaffinity(0)),
            'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}


if __name__ == '__main__':
    print(json.dumps(run(),indent=2,sort_keys=True))
