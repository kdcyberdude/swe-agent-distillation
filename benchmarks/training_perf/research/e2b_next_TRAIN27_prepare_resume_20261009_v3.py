"""Source-only task27 binding regression and held original resource packet."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time

import e2b_next_TRAIN27_group_resume_20261009_v1 as group
import e2b_next_TRAIN27_episode_resume_20261009_v1 as episode
import e2b_next_TRAIN27_collector_resume_20261009_v1 as worker
import e2b_next_TRAIN27_readout_resume_20261009_v1 as reader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
read = lambda path: json.loads(Path(path).read_text())
ref = lambda path: {'path': str(Path(path).absolute()), 'sha256': group.sha(path)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')


def main():
    group.require(sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Source-only CPU45/empty CUDA required')
    resource.setrlimit(resource.RLIMIT_AS, (128*2**20, 128*2**20)); signal.alarm(55)
    began = time.monotonic()
    spec, reset = read(group.PRESPEC), read(group.RESET)
    group.require(group.sha(group.PRESPEC) == group.PRESPEC_SHA and group.sha(group.RESET) == group.RESET_SHA, 'Root selection/reset evidence changed')
    oldfile = HERE/'e2b-next-TRAIN19-resume-20261008-preparation-v1.json'
    old = read(oldfile)
    prior_result = read(HERE/'e2b-next-TRAIN19-readout-resume-20261008-result-v1.json')
    group.require(group.sha(HERE/'e2b-next-TRAIN19-readout-resume-20261008-result-v1.json') == 'f7a003ff9301fa5335f2418a754301da2fb7b33d48ebae8113dd860561f832c5'
        and prior_result['all6_qualified'] is True and prior_result['GPU_receipt']['exit_code'] == 0 and not prior_result['GPU_receipt']['timed_out']
        and prior_result['task_number'] == 19 and prior_result['task_id'] == 'rich_4070'
        and prior_result['actual_real_rewards'] == [0.]*6 and prior_result['original_zero_variance_skip_required'] is True
        and prior_result['optimizer_updates'] is None,'Exact prior19 strict successful original uniform skip required')
    packet = copy.deepcopy(old['packet'])
    packet.update(task_id=group.TASK, cycle_id='E2BTRAIN27_FASTAPI14306_OCT09_GROUP0', Docker_image_alias_contract=worker.image.CONTRACT)
    packet['identity']['snapshot_sha256'] = group.SNAPSHOT_SHA
    group.require('agent_syntax_grade_contract' not in packet, 'Task8-specific classification cannot enter task27')
    files = [Path(__file__), Path(group.__file__), Path(episode.__file__), Path(worker.__file__), Path(reader.__file__),
        Path(worker.image.__file__), worker.image.IDENTITY, oldfile, group.PRESPEC, group.RESET, HERE/'e2b_next_TRAIN27_generate_resume_20261009_v1.py', HERE/'e2b-next-TRAIN27-generation-source-proof-resume-20261009-v1.json', HERE/'e2b-next-TRAIN27-selection-reset-source-proof-resume-20261009-v1.json', HERE/'e2b-next-TRAIN27-reset-resume-20261009-preparation-v1.json', HERE/'e2b-next-TRAIN19-readout-resume-20261008-result-v1.json', HERE/'e2b-next-TRAIN19-readout-resume-20261008-admitted-plan-v1.json',
        Path(reset['primary_upstream']['path']), *map(Path, spec['sources']),
        HERE/'e2b_next_TRAIN27_snapshot_reset_resume_20261009_v1.py',
        HERE/'e2b-next-TRAIN27-root-reset-runner-receipt-resume-20261009-v1.json',
        HERE/'e2b-next-TRAIN27-upstream-fetch-receipt-resume-20261009-v1.json']
    qualified25=read(HERE/'e2b-next-TRAIN25-resume-20261008-admitted-plan-v2.json')
    sources = {**old['source_sha256'], **qualified25['source_sha256'], **{str(path): group.sha(path) for path in files}}
    sources[str(HERE/'e2b-next-TRAIN25-resume-20261008-admitted-plan-v2.json')]=group.sha(HERE/'e2b-next-TRAIN25-resume-20261008-admitted-plan-v2.json')
    sources[spec['previous_strict_CPU_receipt']['path']]=spec['previous_strict_CPU_receipt']['sha256']
    sources[str(HERE/'e2b_next_TRAIN27_prepare_resume_20261009_v1.py')]=group.sha(HERE/'e2b_next_TRAIN27_prepare_resume_20261009_v1.py')
    sources[str(HERE/'e2b-next-TRAIN27-preparer-first-error-source-proof-resume-20261009-v2.json')]=group.sha(HERE/'e2b-next-TRAIN27-preparer-first-error-source-proof-resume-20261009-v2.json')
    for path in (HERE/'e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_v1.py',
        HERE/'e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_test_v1.py',
        HERE/'e2b-next-TRAIN20-suffix-independent-readout-resume-20261008-result-v2.json',
        HERE/'e2b_next_TRAIN27_generate_resume_20261009_v1.py',
        HERE/'e2b-next-TRAIN27-generation-source-proof-resume-20261009-v1.json',
        HERE/'e2b-next-TRAIN21-selection-first-error-resume-20261008-v1.json'):
        sources[str(path)] = group.sha(path)
    earned25=read(HERE/'e2b-next-TRAIN25-readout-resume-20261008-result-v2.json')
    group.require(group.sha(HERE/'e2b-next-TRAIN25-readout-resume-20261008-result-v2.json')=='13bf18019174e7ecddc8c1d534d773a1e333cd79d59f858aa1917bf6e1749b42'
        and earned25['all6_qualified'] is True and earned25['task_number']==25 and earned25['task_id']=='fastapi_14361'
        and earned25['actual_real_rewards']==[0.]*6 and earned25['population_reward_variance']==0
        and earned25['original_zero_variance_skip_required'] is True and earned25['optimizer_updates'] is None
        and spec['previous_complete_original_group']==ref(HERE/'e2b-next-TRAIN25-readout-resume-20261008-result-v2.json'),
        'Actual original earned TRAIN25 must precede TRAIN27')
    sources[str(HERE/'e2b-next-TRAIN25-readout-resume-20261008-result-v2.json')]=group.sha(HERE/'e2b-next-TRAIN25-readout-resume-20261008-result-v2.json')
    sources[reset['snapshot']['path']] = reset['snapshot']['sha256']
    packet['source_sha256'] = sources
    checks = []
    def check(name, ok):
        group.require(ok, name); checks.append(name)
    def reject(name, fn):
        try: fn()
        except ValueError: checks.append(name); return
        raise ValueError('Required task27 rejection absent: '+name)
    def selected_task_gate(selected):
        canonical=read(ROOT/'benchmarks/task_ids.json')
        group.require(selected=={'task_number':27,'instance_id':group.TASK}
            and canonical[selected['task_number']-1]==selected['instance_id']
            and spec['task_number']==selected['task_number']==reset['task_number']
            and spec['instance_id']==selected['instance_id']==reset['task_id'],
            'Outer selected_task canonical/prespec/actual-reset identity must agree')
    selected_task_gate({'task_number':27,'instance_id':group.TASK});checks.append('outer_selected_task27_equals_canonical_prespec_actual_reset')
    reject('wrong_outer_selected_task25_rejected',lambda:selected_task_gate({'task_number':25,'instance_id':group.TASK}))
    deltas = []
    generation=read(HERE/'e2b-next-TRAIN27-generation-source-proof-resume-20261009-v1.json')
    check('actual_reset_receipt_and_previous25_generation_bindings',generation['actual_reset']==ref(group.RESET)
        and generation['actual_prior25']==ref(HERE/'e2b-next-TRAIN25-readout-resume-20261008-result-v2.json'))
    for kind,delta in zip(('group','episode','collector','readout','image_alias'),generation['qualified_source_facade_inverses']):
        qualified=Path(delta['qualified_source']['path']);current=Path(delta['new_source']['path'])
        before,after=qualified.read_text(),current.read_text();expected=before
        for a,b in delta['metadata_bindings']:expected=expected.replace(a,b)
        recovered=after
        for a,b in reversed(delta['metadata_bindings']):recovered=recovered.replace(b,a)
        check('qualified25_'+kind+'_metadata_only_exact_inverse',group.sha(qualified)==qualified25['source_sha256'][str(qualified)]
            and delta['qualified_source']==ref(qualified) and delta['new_source']==ref(current) and expected==after and recovered==before)
        deltas.append(delta)
    row = Path(spec['dataset_row']['path']).read_bytes().splitlines()[spec['dataset_row']['line_number']-1]
    check('exact_root_dataset_line_and_canonical_task', hashlib.sha256(row).hexdigest() == spec['dataset_row']['raw_line_sha256'] and json.loads(row)['instance_id'] == group.TASK)
    group.task_gate(packet); checks.append('positive_root_task_snapshot_seeds_limits_binding')
    for key, wrong in (('task_id', 'requests_7505'), ('seeds', [1,2,3,4,5,6]), ('episode_timeout_seconds', 121), ('learner_sequence_max', 32768)):
        reject('wrong_'+key+'_rejected', lambda key=key, wrong=wrong: group.task_gate({**packet, key: wrong}))
    check('initial_policy_and_actor_recipe_unchanged', all(packet[key] == old['packet'][key] for key in ('initial_adapter', 'actor', 'actor_overrides', 'actor_extra_environment', 'rollout_budget', 'chat_capture_policy', 'seeds', 'learner_sequence_max'))
        and {key:value for key,value in packet['identity'].items() if key!='snapshot_sha256'} == {key:value for key,value in old['packet']['identity'].items() if key!='snapshot_sha256'})
    body, seams = worker.module_source()
    prepared = next(n for n in ast.parse(body).body if isinstance(n, ast.FunctionDef) and n.name=='prepared')
    collectors = next(n for n in prepared.body if isinstance(n, ast.FunctionDef) and n.name=='collectors')
    namespace = {'require': group.require, 'json': json, 'EPISODE': Path(episode.__file__), 'geometry': group.geometry,
        'TASK': group.TASK, 'PRESPEC': group.PRESPEC, 'PRESPEC_SHA': group.PRESPEC_SHA}
    exec(compile(ast.unparse(collectors), str(worker.ORIGINAL)+':source-only-six-callback-fixture', 'exec'), namespace)
    calls = []
    def collect(index, identity, cycle_id):
        calls.append(index)
        return {'attempt_index': index, 'seed': group.SEEDS[index], 'actor_identity': identity, 'cycle_id': cycle_id,
            'task_id': group.TASK, 'snapshot_sha256': group.SNAPSHOT_SHA, 'reset_observed': True, 'tool_attempt': True,
            'reward': 0., 'reward_source': 'grader:SYNTHETIC_CPU_BINDING_FIXTURE_ONLY', 'policy_checkpoint': identity['policy_checkpoint'],
            'policy_version': identity['policy_version'], 'policy_base': identity['base_model'], 'policy_precision': identity['precision'],
            'base_checkpoint_sha256': identity['base_checkpoint_sha256'], 'rollout_id': 'CPU-fixture-'+str(index),
            'environment_reset_id': 'CPU-fixture-reset-'+str(index), 'segments': [{'input_ids':[1,2], 'action_mask':[False,True],
                'old_logprobs':[None,-1.], 'resum_segment_index':0}], 'density_calls':[{}], 'request_token_counts':[{'input_tokens':1,'output_tokens':1}]}
    forbidden = lambda *a, **kw: (_ for _ in ()).throw(ValueError('No learner in CPU collection fixture'))
    fixture = namespace['collectors'](collect_attempt=collect, identity=packet['identity'], cycle_id=packet['cycle_id'],
        learn_export=forbidden, actor_reload=forbidden, fresh_learner_reload=forbidden)
    check('original_all_six_once_and_uniform_skip', calls == list(range(6)) and len(fixture['all6_new_reset_attempts']) == 6
        and fixture['population_reward_variance']==0 and fixture['original_zero_variance_skip_required'] is True and fixture['optimizer_steps'] is None)
    head = subprocess.CompletedProcess(['git','rev-parse','HEAD'],0,episode.HEAD+'\n','')
    def reset_command(args, **kw):
        return subprocess.CompletedProcess(args,0,episode.TREE+'\n' if args[1]=='rev-parse' else '', '')
    original_task = json.loads(row)
    check('source_reset_contract_matches_earned_FastAPI_tree', episode.verify_snapshot_reset(original_task, {'snapshot_sha256':group.SNAPSHOT_SHA}, Path('/CPU-FIXTURE-NO-EXTRACTION'), head, reset_command)['snapshot_tree']==reset['reset']['snapshot_tree'])
    reject('wrong_reconstructed_HEAD_rejected', lambda: episode.verify_snapshot_reset(original_task, {'snapshot_sha256':group.SNAPSHOT_SHA}, Path('/CPU-FIXTURE-NO-EXTRACTION'), subprocess.CompletedProcess([],0,'0'*40+'\n',''), reset_command))
    expected_image = read(worker.image.IDENTITY)['actual_image_id']
    check('original_alias_expected_bytes_gate_accepts', worker.image.image_gate(lambda args, **kw: subprocess.CompletedProcess(args,0,expected_image+'\n',''))['image_alias']==worker.image.ALIAS)
    reject('changed_image_bytes_rejected', lambda: worker.image.image_gate(lambda args, **kw: subprocess.CompletedProcess(args,0,'sha256:'+'0'*64+'\n','')))
    module_spec = importlib.util.spec_from_file_location('_TRAIN27_original_runner_CPU_route_fixture', ROOT/'benchmarks/run_one.py')
    runner = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(runner)
    import tempfile
    commands = []
    def recorded(args, **kw):
        commands.append(list(args)); return subprocess.CompletedProcess(args, 0, 'CPU-fixture-container\n', '')
    runner.command = recorded
    with tempfile.TemporaryDirectory(prefix='e2b-next-TRAIN27-route-fixture-') as temporary:
        tmp = Path(temporary); workspace = tmp/'workspace'; workspace.mkdir()
        runner.bootstrap('CPU-fixture-container', original_task['repo'], tmp/'bootstrap.log', created_at=original_task['created_at'])
        check('original_FastAPI_bootstrap_pin_route', any('/sandbox/pin_fastapi.py' in args for args in commands)
            and (ROOT/'benchmarks/pin_fastapi.py').is_file())
        check('original_FastAPI_bootstrap_no_requests_route', not any('pytest-httpbin==2.1.0' in args for args in commands))
        runner.start_workspace = lambda task, run_dir: workspace
        (tmp/'verify-fixture').mkdir()
        synthetic_task = {**original_task, 'test_patch':'diff --git a/tests/test_cpu_fixture.py b/tests/test_cpu_fixture.py\n--- a/tests/test_cpu_fixture.py\n+++ b/tests/test_cpu_fixture.py\n@@ -0,0 +1 @@\n+pass\n'}
        runner.verify(synthetic_task, '', tmp/'verify-fixture')
        check('original_FastAPI_grader_network_none_binary_pytest_route', any(args[:2] == ['docker','run'] and '--network=none' in args for args in commands)
            and any('pytest' in args and 'tests/test_cpu_fixture.py' in args and 'timeout=120' in args for args in commands)
            and group.TASK not in runner.ENVIRONMENT_EXCLUSIONS)
    public_code = episode.module_source()
    check('original_pytest_restriction_unchanged', "require(verification.get('pytest_exit_code') == 1," in public_code and 'agent_source_syntax_classification' not in public_code)
    check('no_task_specific_classifier_import_or_field', 'syntax_grade' not in body and 'syntax_grade' not in public_code and 'agent_syntax_grade_contract' not in packet
        and not any('syntax_grade' in path for path in sources))
    reader.module_source(); actual_worker=worker.prepared(); actual_parent=actual_worker.prepared(); reader.prepared()
    import e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_v1 as target_exit
    check('exact_target_exit_role_guard_and_original_phase_thread_callback',actual_parent.Parent.gate.__globals__['_resume_bind_roles'] is target_exit.bind_roles
        and actual_parent.Parent.gate.__globals__['_resume_check_thread'] is not target_exit.check_thread)
    check('whole_original_worker_and_strict_reader_source_inverse', len(seams)==9 and len(reader.module_source()[1])==5)
    peak = int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
    group.require(peak<=128*2**20, 'Source-only actual RSS allocation exceeded')
    proof = HERE/'e2b-next-TRAIN27-CPU-proof-resume-20261009-v2.json'
    write(proof, {'schema':'e2b_next_TRAIN27_source_binding_CPU_proof_v1', 'status':'PASS', 'checks':checks, 'checks_passed':len(checks),
        'worker_source_seams':seams, 'reader_source_seams':reader.module_source()[1], 'qualified_route_metadata_deltas':deltas, 'fresh_snapshot_reset':ref(group.RESET),
        'snapshot_extracted_or_large_hash_repeated':False, 'snapshot_stat':{'path':reset['snapshot']['path'], 'size_bytes':Path(reset['snapshot']['path']).stat().st_size},
        'fixtures_are_synthetic_binding_checks_not_episodes_or_rewards':True, 'new_task_outcomes_read':False, 'original_pytest_guard_unchanged':True,
        'CPU':{'affinity':[45], 'wall_seconds':time.monotonic()-began, 'actual_VmHWM_bytes':peak, 'RLIMIT_AS_bytes':128*2**20,
            'actual_RSS_limit_bytes':128*2**20, 'external_seconds':60, 'worker_seconds':55}, 'GPU_Docker_framework_calls':0,
        'schema_field_purposes':{'schema':'Bind the prospective task27 executable to its unique held admission.',
            'prespec_and_selected_task':'Preserve independently selected canonical20 without outcome selection.',
            'snapshot_reset_evidence':'Reuse retained actual clean FastAPI upstream-tree verification while preserving original base commit.',
            'Docker_image_alias_contract':'Keep the original cleanup recipe alias and separately check accepted image byte identity; no task27 grader qualification claim.',
            'summary_input_protocol':'Retain already-qualified model-visible projection, with no new protocol arithmetic change.',
            'worker_reader_CPU_source_proof':'Pin the executable, strict actual reader and the bounded new binding check.'},
        'prior_frozen_large_source_pins_rehashed':False})
    sources[str(proof)] = group.sha(proof)
    sources[str(HERE/'e2b_next_TRAIN27_prepare_resume_20261009_v2.py')]=group.sha(HERE/'e2b_next_TRAIN27_prepare_resume_20261009_v2.py')
    sources[str(HERE/'e2b-next-TRAIN27-resume-20261009-preparation-v2.json')]=group.sha(HERE/'e2b-next-TRAIN27-resume-20261009-preparation-v2.json')
    sources[str(HERE/'e2b-next-TRAIN27-metadata-rejection-resume-20261009-source-proof-v3.json')]=group.sha(HERE/'e2b-next-TRAIN27-metadata-rejection-resume-20261009-source-proof-v3.json')
    decision = 'Collect fresh original SMALL TRAIN27 fastapi_14306 K6 under one initial-policy graph actor with qualified summary and original sandbox alias/exact image identity. Keep original seeds/8steps/120s/512output/32768context/q/masks/grader/denominator6 and uniform skip; no optimizer or task8-specific reward classification.'
    prep = copy.deepcopy(old)
    prep.update(schema='e2b_next_TRAIN27_resident_K6_preparation_v1', default_off=True, dispatch_admitted=False,
        worker=str(Path(worker.__file__)), worker_sha256=group.sha(worker.__file__), prospective_reader=ref(reader.__file__),
        prespec=ref(group.PRESPEC), selected_task={'task_number':27,'instance_id':group.TASK}, snapshot_reset_evidence=ref(group.RESET),
        CPU_source_proof=ref(proof), source_sha256=sources, packet=packet, Docker_image_alias_contract=worker.image.CONTRACT,
        previous_complete_original_group=spec['previous_complete_original_group'], decision=decision,
        hold_reason='HELD for root source/recipe/live-owner/resources review. Fresh bounded exact FastAPI reset evidence pinned; no selected-task outcomes or baseline Docker probe run. Historical exposure means no clean holdout claim.',
        worstcase_cost='Six hard120s episodes=720s plus original startup/owned cleanup within parent1200/controller1290/queue1320. GPU0/5CPU math2/64GiB/30000MiB added cap. No guaranteed variance or completed grades.')
    selected_task_gate(prep['selected_task'])
    prep['packet']['source_sha256'] = sources
    worker.summary_protocol_gate(prep, prep['packet'])
    pfile=HERE/'e2b-next-TRAIN27-resume-20261009-preparation-v3.json'; write(pfile,prep)
    manifest=read(HERE/'e2b-next-TRAIN19-resume-20261008-manifest-preparation-v1.json')
    manifest.update(label='e2b_next_TRAIN27_K6_collectors_resume_20261009_gpu0_v3', decision=decision, hold_reason=prep['hold_reason'],
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(HERE/'e2b-next-TRAIN27-resume-20261009-admitted-plan-v3.json'),'--output','{output}','--run'],
        source_sha256={**sources,str(pfile):group.sha(pfile)})
    queue_spec = importlib.util.spec_from_file_location('_TRAIN27_original_queue_schema', HERE.parent/'gpu_queue.py')
    queue_schema = importlib.util.module_from_spec(queue_spec); queue_spec.loader.exec_module(queue_schema)
    queue_schema.validate(manifest, verify_sources=False)
    mfile=HERE/'e2b-next-TRAIN27-resume-20261009-manifest-preparation-v3.json'; write(mfile,manifest)
    cpu=read(HERE/'e2b-next-TRAIN19-readout-resume-20261008-preparation-v1.json')
    cpu.update(reader=str(Path(reader.__file__)),reader_sha256=group.sha(reader.__file__),CPU_source_proof=ref(proof),
        prespec=ref(group.PRESPEC),source_sha256={**sources,str(pfile):group.sha(pfile)},expected_job_label=manifest['label'],operation=None,
        Docker_image_alias_contract=worker.image.CONTRACT,decision=decision,hold_reason=prep['hold_reason'],
        proposed_CPU_output=str(HERE/'e2b-next-TRAIN27-readout-resume-20261009-result-v2.json'))
    cfile=HERE/'e2b-next-TRAIN27-readout-resume-20261009-preparation-v3.json'; write(cfile,cpu)
    signal.alarm(0)
    print(json.dumps({'status':'FROZEN_HELD_TRAIN27','GPUpreparation':ref(pfile),'manifest':ref(mfile),'CPUpreparation':ref(cfile),
        'CPUproof':ref(proof),'worker':ref(worker.__file__),'reader':ref(reader.__file__),'checks_passed':len(checks),
        'actual_VmHWM_bytes':peak,'sourcepins':len(sources),'GPU_Docker_calls':0},indent=2))


if __name__=='__main__':
    main()
