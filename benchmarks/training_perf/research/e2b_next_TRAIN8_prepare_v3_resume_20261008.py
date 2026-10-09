"""Tiny stdlib recipe/cleanup regression and held original-image-alias packet."""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile
import time
import types

import e2b_next_TRAIN8_collector_v3_resume_20261008 as worker
import e2b_next_TRAIN8_readout_v3_resume_20261008 as reader
import e2b_next_TRAIN8_episode_v3_resume_20261008 as episode
import e2b_next_TRAIN8_image_alias_resume_20261008 as image
from e2b_next_TRAIN8_group_resume_20261008 import require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN8_K6_collectors_resume_20261008_gpu0_v2'
read = lambda path: json.loads(Path(path).read_text())
ref = lambda path: {'path': str(Path(path).absolute()), 'sha256': sha(path)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')


def main():
    require(sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Tiny CPU45/empty CUDA proof required')
    resource.setrlimit(resource.RLIMIT_AS, (200*2**20, 200*2**20)); signal.alarm(55)
    began = time.monotonic()
    oldfile = HERE/'e2b-next-TRAIN8-resume-20261008-preparation-v2.json'
    old = read(oldfile)
    source = HERE/'e2b_full_cycle_parent_v3.py'
    require(sha(source) == old['source_sha256'][str(source)], 'Original cleanup source changed')
    raw = source.read_text(); tree = ast.parse(raw)
    namespace = {'Path': Path, 'json': json, 'subprocess': subprocess, 'read': read, 'require': require,
        'DOCKER': '/usr/bin/docker', 'LABEL': 'codex.e2b_cycle_owner', '_collector_cpuset': '2'}
    seams = []
    for name in ('container_owned', 'container_compliant', 'cleanup_containers'):
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        code = ast.get_source_segment(raw, node)
        if name == 'container_compliant':
            before, after = "== '12,13'", '== _collector_cpuset'
            require(code.count(before) == 1, 'Original already-qualified collector cpuset seam changed')
            changed = code.replace(before, after); require(changed.replace(after, before) == code, 'Cpuset seam inverse differs')
            code = changed; seams.append([before, after])
        exec(compile(code, str(source)+':original-cleanup-fixture', 'exec'), namespace)
    original_intent = JOB/'worker/cycle/containers0/docker0.intent.json'
    intent = read(original_intent)
    expected = read(image.grade.BASELINE)['image_id']
    actual_creation_token = intent['original_command'][-3]
    require(actual_creation_token == expected and actual_creation_token != image.ALIAS, 'Actual v2 digest-token cause differs')
    value = {'Id': Path(intent['cidfile']).read_text().strip(), 'Name': '/'+intent['name'],
        'Config': {'Image': actual_creation_token, 'Labels': {'codex.e2b_cycle_owner': intent['token'], 'codex.e2b_collector_pid': str(intent['collector_pid'])}},
        'HostConfig': {'Memory': 8*2**30, 'NanoCpus': 2*10**9, 'PidsLimit': 256, 'CpusetCpus': '2', 'Privileged': False, 'DeviceRequests': None},
        'Mounts': [{'Source': intent['workspace'], 'Destination': '/workspace'}]}
    checks, fixture_receipts = [], []
    with tempfile.TemporaryDirectory(prefix='e2b-next-TRAIN8-alias-fixture-') as temporary:
        directory = Path(temporary)
        write(directory/'docker0.intent.json', intent)
        def cleanup_case(name, fixture, accepted, ownership=True):
            calls = []; removed = False
            def run(args, **kwargs):
                nonlocal removed
                calls.append(list(args))
                if args[1:3] == ['rm', '-f']:
                    removed = True; return subprocess.CompletedProcess(args, 0, '', '')
                return subprocess.CompletedProcess(args, 1 if removed else 0, '' if removed else json.dumps([fixture]), 'No such container' if removed else '')
            try:
                result = namespace['cleanup_containers'](directory, intent['token'], run)
                require(accepted and result[0]['resource_compliant'] is True, 'Original cleanup accepted unexpected fixture')
            except ValueError:
                require(not accepted, 'Original cleanup rejected expected alias/resource fixture')
            require(removed == ownership, 'Original ownership/removal rule changed')
            checks.append(name); fixture_receipts.append({'name': name, 'accepted': accepted, 'owned_removed': removed, 'argv': calls})
        cleanup_case('actual_digest_creation_token_rejected_by_original_cleanup', value, False)
        good = copy.deepcopy(value); good['Config']['Image'] = image.ALIAS
        cleanup_case('original_alias_exact_original_limits_accepted', good, True)
        for field, wrong in (('Memory', 4*2**30), ('NanoCpus', 10**9), ('PidsLimit', 128), ('CpusetCpus', '0,1'), ('Privileged', True)):
            invalid = copy.deepcopy(good); invalid['HostConfig'][field] = wrong
            cleanup_case('original_'+field+'_violation_still_rejected', invalid, False)
        foreign = copy.deepcopy(good); foreign['Config']['Labels']['codex.e2b_cycle_owner'] = 'foreign'
        cleanup_case('foreign_ownership_not_removed', foreign, False, ownership=False)
    def inspect(args, **kw):
        require(args == ['docker', 'image', 'inspect', image.ALIAS, '--format', '{{.Id}}'], 'Unexpected fixture image query')
        return subprocess.CompletedProcess(args, 0, expected+'\n', '')
    gate = image.image_gate(inspect); checks.append('alias_expected_digest_gate_accepts')
    try:
        image.image_gate(lambda args, **kw: subprocess.CompletedProcess(args, 0, 'sha256:'+'0'*64+'\n', ''))
    except ValueError:
        checks.append('alias_unexpected_digest_gate_rejects')
    else:
        raise ValueError('Alias gate accepted changed image bytes')
    runner = types.SimpleNamespace(IMAGE=image.ALIAS, command=inspect)
    fixture_bind = types.FunctionType(image.bind_runner.__code__, {**image.bind_runner.__globals__,
        'grade': types.SimpleNamespace(projection=types.SimpleNamespace(bind_runner=lambda runner: None))})
    fixture_bind(runner)
    require(runner.IMAGE == image.ALIAS and runner._TRAIN8_IMAGE_ALIAS_EVIDENCE == gate, 'Actual bind function changed alias or omitted digest proof')
    checks.append('actual_v3_bind_code_preserves_alias_and_records_digest')
    require(sha(image.grade.__file__) == old['source_sha256'][str(Path(image.grade.__file__))], 'Frozen v2 classification body changed')
    checks.append('classification_source_exact_v2')
    worker.module_source(); reader.module_source(); episode.module_source()
    checks.append('worker_reader_episode_whole_v2_inverse')
    elapsed = time.monotonic()-began
    peak = int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
    require(peak <= 100*2**20, 'Tiny CPU proof RSS cap exceeded')
    proof = HERE/'e2b-next-TRAIN8-image-alias-CPU-proof-resume-20261008-v3.json'
    write(proof, {'schema': 'e2b_next_TRAIN8_original_cleanup_image_alias_fixture_v3', 'status': 'PASS', 'checks': checks,
        'checks_passed': len(checks), 'actual_intent': ref(original_intent), 'actual_creation_token': actual_creation_token,
        'original_cleanup_source': ref(source), 'existing_cpuset_seam_only': seams, 'cleanup_function_body_unchanged': True,
        'fixtures_are_recorded_Docker_responses_not_actual_container_inspections': True,
        'actual_v2_full_Docker_inspection_not_retained': True, 'fixture_receipts': fixture_receipts,
        'fixture_cpu_quota': 2*10**9, 'fixture_cpuset': '2', 'fixture_cpuset_core_count': 1,
        'fixture_DeviceRequests': None, 'expected_original_alias': image.ALIAS, 'expected_image_id': expected,
        'classification_source_exact_v2': ref(image.grade.__file__), 'worker_source_seams': worker.module_source()[1],
        'reader_source_seams': reader.module_source()[1], 'GPU_Docker_HTTP_framework_calls': 0,
        'CPU': {'affinity': [45], 'wall_seconds': elapsed, 'actual_VmHWM_bytes': peak, 'RLIMIT_AS_bytes': 200*2**20,
            'actual_RSS_limit_bytes': 100*2**20, 'external_seconds': 60, 'worker_seconds': 55},
        'prior_frozen_source_pins_rehashed_during_SFT_pair': False})
    files = [Path(__file__), Path(worker.__file__), Path(reader.__file__), Path(episode.__file__), Path(image.__file__), proof, oldfile,
        HERE/'e2b-next-TRAIN8-resume-20261008-admitted-plan-v2.json', HERE/'e2b-next-TRAIN8-resume-20261008-manifest-v2.json',
        HERE/'e2b-next-TRAIN8-resume-20261008-root-source-admission-v2.json', original_intent]
    files.extend(JOB/name for name in ('job.json', 'launch.json', 'receipt.json'))
    files.extend(JOB/'worker'/name for name in ('executed-plan.json', 'prepared-packet.json', 'next-TRAIN-collector-controller.json'))
    files.extend(JOB/'worker/cycle'/name for name in ('full-cycle-parent.json', 'runtime-packet.json', 'collector0.log'))
    files.extend(p for p in (JOB/'worker/cycle/attempt0').iterdir() if p.is_file())
    sources = {**old['source_sha256'], **{str(p): sha(p) for p in files}}
    prep = copy.deepcopy(old)
    prep.update(schema='e2b_next_TRAIN8_original_image_alias_K6_preparation_v3', worker=str(Path(worker.__file__)), worker_sha256=sha(worker.__file__),
        prospective_reader=ref(reader.__file__), CPU_source_proof=ref(proof), source_sha256=sources,
        Docker_image_alias_contract=image.CONTRACT, actual_original_container_cleanup_fixture=ref(proof),
        failed_image_digest_binding_operation={'job': str(JOB), 'receipt': ref(JOB/'receipt.json')},
        decision='Preserve the original sandbox image alias required by the unchanged ownership/resource cleanup validator, and separately require its current image ID to equal the qualified baseline before parent launch and each collector. Same original v2 syntax classification, policy, q/masks, task8, seeds, limits and K6 denominator.',
        hold_reason='HELD for root source/recipe/resources review after current exclusive SFT comparison. V1/v2 failures and captures immutable. No image tag/build/change, no validator waiver, no GPU dispatch by preparation.')
    prep['packet'].update(source_sha256=sources, Docker_image_alias_contract=image.CONTRACT)
    pfile = HERE/'e2b-next-TRAIN8-resume-20261008-preparation-v3.json'; write(pfile, prep)
    manifest = read(HERE/'e2b-next-TRAIN8-resume-20261008-manifest-preparation-v2.json')
    manifest.update(label='e2b_next_TRAIN8_K6_collectors_resume_20261008_gpu0_v3', decision=prep['decision'], hold_reason=prep['hold_reason'],
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(Path(worker.__file__)), '--plan', str(HERE/'e2b-next-TRAIN8-resume-20261008-admitted-plan-v3.json'), '--output', '{output}', '--run'], source_sha256={**sources, str(pfile): sha(pfile)})
    mfile = HERE/'e2b-next-TRAIN8-resume-20261008-manifest-preparation-v3.json'; write(mfile, manifest)
    cpu = read(HERE/'e2b-next-TRAIN8-readout-resume-20261008-preparation-v2.json')
    cpu.update(reader=str(Path(reader.__file__)), reader_sha256=sha(reader.__file__), CPU_source_proof=ref(proof),
        expected_job_label=manifest['label'], source_sha256={**sources, str(pfile): sha(pfile)}, operation=None,
        Docker_image_alias_contract=image.CONTRACT, decision=prep['decision'], hold_reason=prep['hold_reason'],
        proposed_CPU_output=str(HERE/'e2b-next-TRAIN8-readout-resume-20261008-result-v3.json'))
    cfile = HERE/'e2b-next-TRAIN8-readout-resume-20261008-preparation-v3.json'; write(cfile, cpu)
    signal.alarm(0)
    print(json.dumps({'status': 'FROZEN_HELD_ORIGINAL_IMAGE_ALIAS_V3', 'GPUpreparation': ref(pfile), 'manifest': ref(mfile), 'CPUpreparation': ref(cfile),
        'CPUproof': ref(proof), 'worker': ref(worker.__file__), 'reader': ref(reader.__file__), 'checks_passed': len(checks),
        'proof_wall_seconds': elapsed, 'actual_VmHWM_bytes': peak, 'sourcepins': len(sources), 'GPU_Docker_calls': 0}, indent=2))


if __name__ == '__main__':
    main()
