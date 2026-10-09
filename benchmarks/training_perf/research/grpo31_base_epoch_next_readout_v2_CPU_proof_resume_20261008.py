"""Prospective actual-shape archive and index repair proof; stdlib, no outcomes."""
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
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grpo31_base_epoch_next_readout_v2_resume_20261008 as reader

CHECKS = []


def check(name, value):
    if not value:
        raise AssertionError(name)
    CHECKS.append(dict(name=name, PASS=True))


def reject(name, function):
    try:
        function()
    except (ValueError, KeyError, TypeError):
        check(name, True)
    else:
        raise AssertionError('Expected rejection: ' + name)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def function(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def main():
    began = time.monotonic()
    os.sched_setaffinity(0, {38, 39})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    seed2 = 'grpo31-base-epoch-group-seed2-resume-20261008'
    held_plan = json.loads((HERE / (seed2 + '-preparation-v1.json')).read_text())
    held_manifest = json.loads((HERE / (seed2 + '-manifest-preparation-v1.json')).read_text())
    held_CPU = json.loads((HERE / (seed2 + '-readout-preparation-v1.json')).read_text())
    for index in range(2, 6):
        prefix = reader.prior.supervisor.names(index)
        namespace = reader.prepared(index)
        original, _, _ = reader.prior.tree(index)
        repaired = reader.qualified.correct_archive(copy.deepcopy(original))
        inverse = copy.deepcopy(repaired)
        changed = 0
        new = "set(job) - set(prepared_manifest) == {'dispatch_allowed'} and job['dispatch_admitted'] is False and (job['default_off'] is True) and (prepared_manifest['dispatch_admitted'] is False) and (prepared_manifest['default_off'] is True) and (job['dispatch_allowed'] is True)"
        for node in ast.walk(function(inverse, 'archive_gate')):
            if isinstance(node, ast.BoolOp) and ast.unparse(node) == new:
                old = ast.parse("set(job)-set(prepared_manifest)=={'dispatch_allowed'} and job['dispatch_admitted'] is True and job['default_off'] is False", mode='eval').body
                node.__dict__.clear(); node.__dict__.update(old.__dict__); changed += 1
        check(f'{index}: sole archive predicate inverse exact', changed == 1 and ast.dump(inverse, include_attributes=False) == ast.dump(original, include_attributes=False))
        check(f'{index}: full assess/density AST unchanged', ast.dump(function(original, 'assess'), include_attributes=False) == ast.dump(function(repaired, 'assess'), include_attributes=False))
        affinity, seams = reader.affinity_tree(index)
        inverse = copy.deepcopy(affinity)
        for node in ast.walk(inverse):
            if isinstance(node, ast.keyword) and node.arg in ('bounded_attempt_index', 'requested_attempt_index'):
                node.value.value = 1
            if isinstance(node, ast.Compare) and ast.unparse(node) == f"manifest['bounded_attempt_index'] != {index}":
                node.comparators[0].value = 1
        check(f'{index}: three affinity seams inverse exact', set(seams.values()) == {1} and ast.dump(inverse, include_attributes=False) == ast.dump(reader.qualified._affinity_tree, include_attributes=False))
        check(f'{index}: append CPU preparation and admission routes', namespace['CPU_PREP'] == HERE / (prefix + '-readout-preparation-v2.json') and namespace['ADMITTED'] == HERE / (prefix + '-readout-admitted-plan-v3.json'))
        check(f'{index}: all original numeric/service helper identities unchanged', namespace['numeric_episode_gate'] is reader.prior.prior.numeric_episode_gate and namespace['service_affinity_gate'] is reader.prior.prior.service_affinity_gate)
        check(f'{index}: original CPU admission body unchanged', namespace['admission'].__code__.co_code == reader.prior.prior.admission.__code__.co_code)
        episode_out = namespace['ROOT'] / 'synthetic-episode'
        props = {'CPU_affinity': [18, 19]}
        owner = {'invocation_id': 'synthetic-owned-epoch'}
        episode_manifest = {'bounded_attempt_index': index}
        witness = dict(manifest_path=str(episode_out / 'manifest.json'), artifact_root=str(episode_out), CPU_affinity=[18, 19], CUDA_VISIBLE_DEVICES='',
            CPU_thread_environment=dict(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2'), episode_timeout_seconds=1800,
            retry_count=0, bounded_attempt_index=index, requested_attempt_index=index, planned_attempts=6, invocation_id=owner['invocation_id'])
        affinity_gate = namespace['episode_affinity_gate']
        affinity_gate(witness, props, owner, episode_manifest, episode_out)
        check(f'{index}: complete actual-index preguard schema accepted', True)
        for name, field, value in [('old bounded index0', 'bounded_attempt_index', 0), ('old requested index0', 'requested_attempt_index', 0),
            ('prior bounded index1', 'bounded_attempt_index', 1), ('prior requested index1', 'requested_attempt_index', 1),
            ('foreign epoch', 'invocation_id', 'foreign'), ('changed CPU affinity', 'CPU_affinity', [0, 1]),
            ('wrong source artifact', 'artifact_root', str(episode_out) + '-foreign'), ('wrong manifest path', 'manifest_path', 'foreign'),
            ('CUDA exposed to episode', 'CUDA_VISIBLE_DEVICES', 'GPU-foreign'), ('reduced original1800s', 'episode_timeout_seconds', 120),
            ('retry changed', 'retry_count', 1), ('denominator changed', 'planned_attempts', 2),
            ('thread environment changed', 'CPU_thread_environment', dict(OMP_NUM_THREADS='1', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2'))]:
            reject(f'{index}: affinity {name}', lambda field=field, value=value: affinity_gate(dict(witness, **{field: value}), props, owner, episode_manifest, episode_out))
        reject(f'{index}: manifest prior-index rejected', lambda: affinity_gate(witness, props, owner, {'bounded_attempt_index': 0}, episode_out))
        reject(f'{index}: manifest foreign next-index rejected', lambda: affinity_gate(witness, props, owner, {'bounded_attempt_index': index + 1}, episode_out))
        reject(f'{index}: extra preguard metadata rejected', lambda: affinity_gate(dict(witness, foreign=True), props, owner, episode_manifest, episode_out))
        reject(f'{index}: episode three cores rejected', lambda: affinity_gate(witness, {'CPU_affinity': [18, 19, 20]}, owner, episode_manifest, episode_out))
        # Exact seed2 held contract, with only future routing fields replaced for
        # generic indices. No real job, density, service, or outcome is loaded.
        def route(value):
            if isinstance(value, str):
                return value.replace(seed2, prefix).replace('grpo31_BASE_epoch_seed2_resume_20261008_v2', namespace['JOB'].name)
            if isinstance(value, dict):
                return {route(key): route(item) for key, item in value.items()}
            if isinstance(value, list):
                return [route(item) for item in value]
            return value
        prepared_plan = route(copy.deepcopy(held_plan)); prepared_plan['bounded_attempt_index'] = index
        prepared_manifest = route(copy.deepcopy(held_manifest))
        GPU_path = str(namespace['GPU_PLAN'])
        review_path = str(HERE / f'synthetic-seed{index}-root-review.json')
        review_sha = hashlib.sha256(review_path.encode()).hexdigest()
        plan_sha = hashlib.sha256(GPU_path.encode()).hexdigest()
        manifest_path = str(HERE / f'synthetic-seed{index}-actual-manifest.json')
        manifest_sha = hashlib.sha256(manifest_path.encode()).hexdigest()
        extra_path = str(Path(reader.__file__).resolve()); extra_sha = digest(extra_path)
        plan = dict(prepared_plan, dispatch_admitted=True, default_off=False,
            root_source_admission={'path': review_path, 'sha256': review_sha},
            source_sha256={**prepared_plan['source_sha256'], review_path: review_sha, extra_path: extra_sha})
        job = dict(prepared_manifest, dispatch_allowed=True, source_sha256={**plan['source_sha256'], GPU_path: plan_sha})
        command = [value.replace('{output}', str(namespace['JOB'] / 'worker')) for value in job['command']]
        uuids = ['GPU-synthetic-' + str(i) for i in (2, 3, 4, 5)]
        job_sha = hashlib.sha256(str(index).encode()).hexdigest()
        launch = dict(command=command, gpus=job['gpus'], uuids=uuids, environment={'CUDA_VISIBLE_DEVICES': ','.join(uuids)}, job_sha256=job_sha,
            cores=list(range(21)), source_sha256=copy.deepcopy(job['source_sha256']))
        receipt = dict(exit_code=0, reason='completed', timed_out=False, wall_seconds=391., command=command, gpus=job['gpus'], label=namespace['JOB'].name)
        spec = dict(GPU_manifest={'path': manifest_path, 'sha256': manifest_sha}, GPU_admitted_plan={'path': GPU_path, 'sha256': plan_sha})
        table = {str(namespace['JOB'] / 'job.json'): job, str(namespace['JOB'] / 'receipt.json'): receipt, str(namespace['JOB'] / 'launch.json'): launch,
            manifest_path: job, str(namespace['MANIFEST_PREP']): prepared_manifest, GPU_path: plan, str(namespace['GPU_PREP']): prepared_plan,
            review_path: {'status': 'synthetic-root-review'}, str(namespace['ROOT'] / 'grpo_workstation_lab/inventory/hardware.json'):
                {'gpus': [{'uuid': 'GPU-synthetic-' + str(i)} for i in range(7)]}}
        sha_map = {**job['source_sha256'], manifest_path: manifest_sha, str(namespace['JOB'] / 'job.json'): job_sha}
        sha_map.update({str(namespace['JOB'] / 'sources' / value): value for value in job['source_sha256'].values()})
        namespace['read'] = lambda path: table[str(path)]
        namespace['sha'] = lambda path: sha_map[str(path)]
        archive = namespace['archive_gate']
        check(f'{index}: full held actual-contract archive positive with all source pins', archive(spec)[0] is plan)
        def mutation(name, target, field, value, fn=lambda: archive(spec)):
            previous = target[field]
            target[field] = value
            try:
                reject(f'{index}: {name}', fn)
            finally:
                target[field] = previous
        for field, value in [('dispatch_admitted', True), ('default_off', False), ('dispatch_allowed', False), ('timeout_seconds', 3601),
            ('cpu_threads', 20), ('max_ram_gib', 145), ('gpus', [2, 3, 4, 6]), ('kind', 'performance'),
            ('diagnostic_timing', False), ('environment', {'FOREIGN': '1'}), ('root_authorized_once', False), ('max_gpu_memory_mib', {'2': 23001, '3': 23000, '4': 23000, '5': 30000})]:
            mutation('queued manifest ' + field, job, field, value)
        mutation('held preparation dispatch flag', prepared_manifest, 'dispatch_admitted', True)
        mutation('held preparation default flag', prepared_manifest, 'default_off', False)
        job['foreign_metadata'] = True
        reject(f'{index}: unapproved manifest addition', lambda: archive(spec)); del job['foreign_metadata']
        for field, value in [('dispatch_admitted', False), ('default_off', True), ('bounded_attempt_index', index + 1)]:
            mutation('GPU plan ' + field, plan, field, value)
        plan['foreign_metadata'] = True
        reject(f'{index}: unapproved plan addition', lambda: archive(spec)); del plan['foreign_metadata']
        for field, value in [('exit_code', 1), ('reason', 'timeout'), ('timed_out', True), ('wall_seconds', 3601.), ('wall_seconds', 0.)]:
            mutation('receipt ' + field, receipt, field, value)
        receipt['resource_violation'] = 'synthetic'
        reject(f'{index}: resource violation receipt', lambda: archive(spec)); del receipt['resource_violation']
        for field, value in [('uuids', ['foreign'] * 4), ('cores', [0] * 21), ('job_sha256', '9' * 64), ('command', ['foreign']), ('gpus', [2, 3, 4, 6])]:
            mutation('launch ' + field, launch, field, value)
        mutation('actual CUDA UUID environment', launch, 'environment', {'CUDA_VISIBLE_DEVICES': 'foreign'})
        mutation('launch source closure', launch, 'source_sha256', {})
        name = next(iter(prepared_plan['source_sha256']))
        mutation('prepared source digest change', prepared_plan['source_sha256'], name, '9' * 64)
        mutation('current source digest change', sha_map, name, '9' * 64)
        archived = str(namespace['JOB'] / 'sources' / job['source_sha256'][name])
        mutation('archived source digest change', sha_map, archived, '9' * 64)
        reject(f'{index}: foreign job route', lambda: archive(spec, namespace['JOB'].with_name('foreign')))
        check(f'{index}: archive positive restored after all negatives', archive(spec)[0] is plan)
        CPU = route(copy.deepcopy(held_CPU)); CPU['bounded_attempt_index'] = index
        CPU['reader'] = dict(path=extra_path, sha256=extra_sha)
        CPU['command'][1] = extra_path
        CPU['command'][CPU['command'].index('--plan') + 1] = str(namespace['ADMITTED'])
        CPU_prep_sha = hashlib.sha256(str(namespace['CPU_PREP']).encode()).hexdigest()
        CPU_review_path = str(HERE / f'synthetic-CPU-seed{index}-root-review.json')
        CPU_review_sha = hashlib.sha256(CPU_review_path.encode()).hexdigest()
        CPU_actual = dict(CPU, dispatch_admitted=True, default_off=False, **spec,
            root_source_admission={'path': CPU_review_path, 'sha256': CPU_review_sha},
            source_sha256={**CPU['source_sha256'], str(namespace['CPU_PREP']): CPU_prep_sha,
                manifest_path: manifest_sha, GPU_path: plan_sha, CPU_review_path: CPU_review_sha})
        sha_map.update(CPU_actual['source_sha256'])
        table.update({manifest_path: job, GPU_path: plan, CPU_review_path: {'status': 'synthetic-CPU-review'}})
        admission = lambda: namespace['admission'](CPU_actual, CPU, namespace['ADMITTED'])
        admission(); check(f'{index}: full CPU actual contract positive on v3 route', True)
        mutation('CPU unadmitted', CPU_actual, 'dispatch_admitted', False, admission)
        mutation('CPU default off', CPU_actual, 'default_off', True, admission)
        mutation('CPU foreign index', CPU_actual, 'bounded_attempt_index', index + 1, admission)
        mutation('CPU protected worker changed', CPU_actual, 'reader', {'path': 'foreign', 'sha256': '9' * 64}, admission)
        mutation('CPU source closure missing', CPU_actual, 'source_sha256', {}, admission)
        mutation('CPU premature GPU held binding', CPU, 'GPU_manifest', spec['GPU_manifest'], admission)
        reject(f'{index}: CPU prior-v2 admission route rejected', lambda: namespace['admission'](CPU_actual, CPU, namespace['ADMITTED'].with_name(prefix + '-readout-admitted-plan-v2.json')))
        CPU_actual['foreign_metadata'] = True
        reject(f'{index}: CPU extra metadata rejected', admission); del CPU_actual['foreign_metadata']
        admission(); check(f'{index}: CPU actual positive restored', True)
    default = subprocess.run(['/usr/bin/python3', str(Path(reader.__file__).resolve())], text=True, capture_output=True, timeout=30)
    check('actual append-only CLI default off without payload', default.returncode == 0 and json.loads(default.stdout) == {'status': 'DEFAULT_OFF', 'GPU_calls': 0, 'framework_imports': 0, 'payload_reads': 0})
    check('all runtime/framework/model libraries absent', not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton', 'litellm', 'minisweagent')))
    paths = [Path(__file__), Path(reader.__file__), reader.SOURCE, reader.QUALIFIED,
        HERE / 'grpo31_base_epoch_group_readout_v2_CPU_proof_resume_20261008.py', HERE / (seed2 + '-preparation-v1.json'),
        HERE / (seed2 + '-manifest-preparation-v1.json'), HERE / (seed2 + '-readout-preparation-v1.json')]
    value = dict(schema='grpo31_BASE_next_metadata_reader_repair_CPU_proof_v2', status='PASS', checks=CHECKS,
        original_density_math_and_all_action_gates_unchanged=True, archive_predicate_inverse_exact=True,
        affinity_three_literal_inverse_exact=True, supported_original_attempt_indices=[2, 3, 4, 5],
        synthetic_contract='Full frozen seed2 held GPU and CPU preparation/manifest fields and source closure, actual admitted flags, explicit dispatch_allowed, and original21CPU144GiB/3600s resources. Index2..5 routing and all negative cases checked without outcomes.',
        prior_111_route_checks_not_a_full_actual_contract_proof=True, old_reader_v1_admission_blocked=True,
        source_sha256={str(path): digest(path) for path in paths}, actual_future_payload_or_density_reads=0,
        optimizer_admission=False, K6_admission=False, full_cycle_admission=False, quality_admission=False,
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), wall_seconds=time.monotonic() - began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, GPU_calls=0, framework_imports=0, service_calls=0))
    output = HERE / 'grpo31-base-epoch-next-resume-20261008-readout-CPU-proof-v2.json'
    with output.open('x') as stream:
        json.dump(value, stream, indent=2); stream.write('\n')
    print(json.dumps(dict(status='PASS', checks=len(CHECKS), path=str(output), sha256=digest(output), CPU_resources=value['CPU_resources'])))


if __name__ == '__main__':
    main()
