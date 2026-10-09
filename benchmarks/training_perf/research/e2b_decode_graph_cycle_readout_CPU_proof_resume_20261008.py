"""Tiny prospective archive/route/source negatives; no future cycle outcomes."""
import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2b_decode_graph_cycle_readout_v2_resume_20261008 as reader


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    began = time.monotonic(); checks = []

    def check(name, value):
        if not value:
            raise AssertionError(name)
        checks.append(name)

    def rejects(name, call):
        try:
            call()
        except (ValueError, KeyError, AssertionError):
            checks.append(name)
        else:
            raise AssertionError(name + ' accepted')

    basis = reader.load(reader.BASIS, '_CPU_original_readout_source')
    code, seams = reader.basis_source(basis)
    original = inspect.getsource(basis.detailed)
    for before, after in reversed(seams):
        check('unique inverse readout seam ' + before[:55], code.count(after) == 1)
        code = code.replace(after, before)
    check('entire original semantic/state/objective/energy AST restored', code == original
          and ast.dump(ast.parse(code)) == ast.dump(ast.parse(original)))
    check('pure stdlib imports only', not any(k in sys.modules for k in ('torch', 'vllm', 'numpy', 'pynvml')))
    rejects('root operation metadata required', lambda: reader.admitted({'operation': None}))

    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        prep = copy.deepcopy(reader.read(HERE / 'e2b-decode-graph-cycle-resume-20261008-preparation-v2.json'))
        # Small real-source archive, structurally identical to the actual
        # closure contract. Large checkpoint/fixtures are not read here.
        paths = [Path(reader.worker.__file__).resolve(), reader.inherited.OBSERVER,
                 reader.inherited.RUNNER, reader.inherited.PROBE, reader.inherited.PREVIOUS_PROBE]
        prep['source_sha256'] = {str(path): reader.sha(path) for path in paths}
        prep['packet']['source_sha256'] = prep['source_sha256']
        prep_path = directory / 'preparation.json'; write(prep_path, prep)
        prep_link = {'path': str(prep_path), 'sha256': reader.sha(prep_path)}
        executed = copy.deepcopy(prep)
        executed.update(dispatch_admitted=True, default_off=False,
                        source_sha256={**prep['source_sha256'], str(prep_path): prep_link['sha256']})
        actual_path = directory / 'admitted.json'; write(actual_path, executed)
        actual_link = {'path': str(actual_path), 'sha256': reader.sha(actual_path)}
        job = directory / 'e2b_decode_graph_fullcycle_resume_20261008_gpu0_v3'
        (job / 'worker').mkdir(parents=True); (job / 'sources').mkdir()
        manifest = reader.read(HERE / 'e2b-decode-graph-cycle-resume-20261008-manifest-preparation-v2.json')
        manifest.update(dispatch_allowed=True, source_sha256={**executed['source_sha256'], str(actual_path): actual_link['sha256']})
        manifest['command'][3] = str(actual_path)
        write(job / 'job.json', manifest)
        manifest_link = {'path': str(job / 'job.json'), 'sha256': reader.sha(job / 'job.json')}
        for path, digest in manifest['source_sha256'].items():
            (job / 'sources' / digest).write_bytes(Path(path).read_bytes())
        command = [part.replace('{output}', str(job / 'worker')) for part in manifest['command']]
        launch = {'gpus': [0], 'uuids': reader.UUIDS, 'cores': [21, 22, 23, 24, 25], 'pid': 123,
                  'source_sha256': manifest['source_sha256'], 'job_sha256': manifest_link['sha256'], 'command': command,
                  'environment': {'CUDA_VISIBLE_DEVICES': reader.UUIDS[0], 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
                                  'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}}
        receipt = {'label': job.name, 'gpus': [0], 'command': command, 'reason': 'completed',
                   'exit_code': 1, 'timed_out': False, 'resource_violation': None, 'wall_seconds': 20.0}
        actual_route = reader.resources.route(launch['cores'])
        packet = {**executed['packet'], 'source_sha256': executed['source_sha256'], 'phase_resource_route': actual_route,
                  'gpus': [0], 'server_cores': actual_route['actor'], 'learner_cores': actual_route['learner'],
                  'collector_cores': actual_route['collector']}
        controller = {'schema': 'e2b_graph_fullcycle_controller_v2', 'worker_sha256': executed['worker_sha256'],
            'plan_sha256': actual_link['sha256'], 'allocated_cores': launch['cores'], 'actual_phase_resource_route': actual_route,
            'physical_gpus': [0], 'learner_device_changed': True, 'learner_numerical_qualified': False,
            'original_parent_seconds': 1200, 'controller_seconds': 1290, 'complete_controller_wall_seconds': 19.0,
            'protocol': reader.PROTOCOL, 'original_onpolicy_failure': 'FAILED_UNCHANGED', 'sampling_or_objective_changes': False,
            'performance_qualified': False, 'quality_qualified': False, 'automatic_promotion': False,
            'status': 'GRAPH_FULLCYCLE_CONTROLLER_FAILURE_RETAINED'}
        files = {job / 'launch.json': launch, job / 'receipt.json': receipt,
                 job / 'worker/executed-plan.json': executed, job / 'worker/prepared-packet.json': packet,
                 job / 'worker/graph-cycle-controller.json': controller}
        for path, value in files.items(): write(path, value)
        plan = {'operation': {'job': str(job), 'preparation': prep_link, 'admitted_plan': actual_link,
                             'manifest': manifest_link, 'root_metadata': {}, 'root_sources': {}},
                'expected_job_label': job.name}
        admitted = reader.admitted(plan)
        check('complete current five-core actual-schema admission', admitted[0] == job and admitted[2] == packet)
        report = reader.assess(plan)
        check('failed-prefix with no parent preserved without qualification', report['status'] == 'NO_PARENT_REPORT_FAILURE_RETAINED'
              and report['genuine_GRPO_training_qualified'] is False and report['performance_qualified'] is False)
        for name, path, key, value in (
            ('old GPU2 lease', job / 'launch.json', 'gpus', [0, 2]),
            ('14 old cores', job / 'launch.json', 'cores', list(range(14))),
            ('wrong actual UUID', job / 'launch.json', 'uuids', ['wrong']),
            ('command changed', job / 'receipt.json', 'command', command + ['--extra']),
            ('queue timeout', job / 'receipt.json', 'timed_out', True),
            ('queue cost exceeded', job / 'receipt.json', 'wall_seconds', 1320.1),
            ('nonfinite queue cost', job / 'receipt.json', 'wall_seconds', float('inf')),
            ('resource violation', job / 'receipt.json', 'resource_violation', {'GPU0': 30001}),
            ('hidden source extras', job / 'worker/executed-plan.json', 'unexpected', True),
            ('SM89 numerical inheritance', job / 'worker/graph-cycle-controller.json', 'learner_numerical_qualified', True),
            ('objective claim', job / 'worker/graph-cycle-controller.json', 'sampling_or_objective_changes', True),
            ('automatic promotion', job / 'worker/graph-cycle-controller.json', 'automatic_promotion', True),
        ):
            saved = copy.deepcopy(files[path]); bad = copy.deepcopy(saved); bad[key] = value
            if name == 'nonfinite queue cost':
                path.write_text(json.dumps(bad))
            else:
                write(path, bad)
            rejects(name, lambda: reader.admitted(plan))
            write(path, saved)
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            bad = copy.deepcopy(launch); bad['environment'][key] = '4'; write(job / 'launch.json', bad)
            rejects('old thread environment ' + key, lambda: reader.admitted(plan))
            write(job / 'launch.json', launch)
        bad = copy.deepcopy(packet); bad['learner_cores'] = [23, 24]; write(job / 'worker/prepared-packet.json', bad)
        rejects('actual learner escaped phase cores', lambda: reader.admitted(plan)); write(job / 'worker/prepared-packet.json', packet)
        digest = next(iter(manifest['source_sha256'].values())); archived = job / 'sources' / digest
        saved = archived.read_bytes(); archived.write_bytes(saved + b'changed')
        rejects('archived source byte tamper', lambda: reader.admitted(plan)); archived.write_bytes(saved)
        roles_path = job / 'worker/cpu-partition-bindings.jsonl'
        labels = ['actor0', *[f'collector{i}' for i in range(6)], 'update', 'actor1', 'restore']
        rows = []
        for i, label in enumerate(labels):
            core_role = 'actor' if label.startswith('actor') else 'collector' if label.startswith('collector') else 'learner'
            rows.append({'binding': 'spawned_group', 'pid': 500 + i, 'pgid': 500 + i, 'sid': 500 + i,
                         'ppid': 123, 'ticks': 100 + i, 'uid': os.getuid(), 'cores': actual_route[core_role],
                         'label': label, 'wall_time_ns': 1000 + i})
        roles_path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        roles = reader.phase_roles(job / 'worker', launch, actual_route)
        check('all10 actual phase cores/source-bound start/session groups', roles['labels'] == labels)
        for key, value in (('cores', [8, 9, 10, 11]), ('pgid', 700), ('ppid', 999), ('ticks', 0), ('label', 'unknown')):
            bad = copy.deepcopy(rows); bad[7][key] = value
            roles_path.write_text(''.join(json.dumps(row) + '\n' for row in bad))
            rejects('actual role ' + key, lambda: reader.phase_roles(job / 'worker', launch, actual_route))
        roles_path.unlink()
        check('absent role receipt reports failed-prefix', reader.phase_roles(job / 'worker', launch, actual_route)['receipt_present'] is False)
    default = subprocess.run([sys.executable, str(Path(reader.__file__).resolve())], text=True, capture_output=True, check=True)
    check('actual reader default off', json.loads(default.stdout) == {
        'status': 'default_off', 'GPU_calls': 0, 'framework_imports': 0, 'future_outcome_reads': 0})
    check('no frameworks at proof end', not any(k in sys.modules for k in ('torch', 'vllm', 'numpy', 'pynvml')))
    result = {'schema': 'e2b_graph_phase_cycle_readout_CPU_proof_v1', 'status': 'PASS', 'checks': checks,
              'check_count': len(checks), 'wall_seconds': time.monotonic() - began,
              'max_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'actual_CPU_affinity': sorted(os.sched_getaffinity(0)), 'framework_GPU_service_Docker_calls': 0,
              'future_outcomes_read': False, 'real_model_numerical_proof': False,
              'source_sha256': {str(Path(p).resolve()): reader.sha(p) for p in (__file__, reader.__file__)}}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
