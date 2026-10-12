"""Read the closed permission failure and audit the minimal parent3 repair on CPU."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import time
from types import SimpleNamespace

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
B = ROOT/'benchmarks/results/training_perf'
JOB = B/'gpu_queue/jobs/baseline32k-unsloth-large-GRPO32K-sharded-v2'
OUT = H/'baseline32k-unsloth-large-parallel-readout-v2.json'


def read(path):
    assert path.stat().st_size <= 2**20
    raw = path.read_bytes()
    return raw, dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def node(text, name):
    return next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)


def main():
    began = time.monotonic(); assert not OUT.exists()
    raw, queue_ref = read(JOB/'receipt.json'); queue = json.loads(raw)
    raw, parent_ref = read(JOB/'worker/controller.json'); parent = json.loads(raw)
    raw, worker_ref = read(B/'baseline32k-unsloth-large-GRPO32K-sharded-v2/reference.json'); result = json.loads(raw)
    assert queue['exit_code'] == parent['exit_code'] == 1 and queue['reason'] == 'completed'
    assert result['closed'] and not result['passed']
    assert parent['reference_receipt_sha256'] == worker_ref['sha256']
    assert result['error'] == "PermissionError: [Errno 13] Permission denied: '/native-model/config.json'"
    assert result['stage'] == 'native_QAT_metadata_and_environment_gate'
    assert not result['steps'] and result['verified_genuine_GRPO_updates'] == 0
    assert not result['placement_audits'] and not result['generation'] and not result['loss_inputs']
    p2 = H/'baseline32k-unsloth-large-GRPO32K-sharded-controller-v2.py'
    p3 = H/'baseline32k-unsloth-large-GRPO32K-sharded-controller-v3.py'
    old_raw, old_ref = read(p2); new_raw, new_ref = read(p3)
    old = old_raw.decode(); new = new_raw.decode()
    assert new_ref['sha256'] == 'ac6997970018931e29b4e937613e92c447a792532777fc8267a44ae8ba32f4a3'
    expected = old
    changes = [
        ('baseline32k-unsloth-large-GRPO32K-sharded-admitted-v2.json', 'baseline32k-unsloth-large-GRPO32K-sharded-admitted-v3.json'),
        ('gemma-swe-unsloth-large-grpo32k-sharded-v2', 'gemma-swe-unsloth-large-grpo32k-sharded-v3'),
        ('baseline32k-unsloth-large-GRPO32K-sharded-v2', 'baseline32k-unsloth-large-GRPO32K-sharded-v3'),
        ("'--cap-drop', 'ALL',\n", "'--cap-drop', 'ALL', '--cap-add', 'DAC_READ_SEARCH',\n"),
        ("        assert actual['HostConfig']['GroupAdd'] == [str(os.getgid())]\n",
         "        assert actual['HostConfig']['GroupAdd'] == [str(os.getgid())]\n        assert actual['HostConfig']['CapDrop'] == ['ALL'] and actual['HostConfig']['CapAdd'] == ['DAC_READ_SEARCH']\n"),
    ]
    for before, after in changes:
        assert before in expected; expected = expected.replace(before, after)
    assert expected == new
    assert ast.dump(node(old,'queue_ingress'),include_attributes=False) == ast.dump(node(new,'queue_ingress'),include_attributes=False)
    assert ast.get_source_segment(old,node(old,'queue_ingress')) == ast.get_source_segment(new,node(new,'queue_ingress'))
    run = node(new,'run')
    command = next(n for n in ast.walk(run) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='command' for t in n.targets))
    scope = dict(NAME='new-owned-name',OWNER='new-owned-label',CPU_CORES=[4,5,6,7],
        plan={'GPU_UUIDs':['uuid0','uuid1','uuid5'],'worker':{'path':'/owned/worker.py'}},
        durable=Path('/owned/output'),os=SimpleNamespace(getgid=lambda:1000))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[command],type_ignores=[])),str(p3)+':actual command','exec'),scope)
    argv = scope['command']
    assert argv[argv.index('--cap-drop')+1] == 'ALL'
    assert argv[argv.index('--cap-add')+1] == 'DAC_READ_SEARCH' and argv.count('--cap-add') == 1
    assert '--read-only' in argv and argv[argv.index('--cpuset-cpus')+1] == '4,5,6,7'
    guard = next(n for n in ast.walk(run) if isinstance(n,ast.Assert) and 'CapAdd' in ast.unparse(n))
    code = compile(ast.fix_missing_locations(ast.Module(body=[guard],type_ignores=[])),str(p3)+':actual inspect guard','exec')
    exec(code,{'actual':{'HostConfig':{'CapDrop':['ALL'],'CapAdd':['DAC_READ_SEARCH']}}})
    rejected = []
    for label, drop, add in [('missing_cap',['ALL'],None),('extra_cap',['ALL'],['DAC_READ_SEARCH','DAC_OVERRIDE']),('missing_drop',[],['DAC_READ_SEARCH'])]:
        try: exec(code,{'actual':{'HostConfig':{'CapDrop':drop,'CapAdd':add}}})
        except AssertionError: rejected.append(label)
        else: raise AssertionError(label+' accepted')
    raw, permission_ref = read(H/'baseline32k-unsloth-native-QAT-read-permission-v1.json')
    permission = json.loads(raw); actual_permission = json.loads(permission['stdout'])
    assert permission['passed'] and permission['exit_code'] == 0 and permission['GPU_actions'] == permission['framework_imports'] == 0
    assert actual_permission['config_sha256'] == 'b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2'
    assert actual_permission['uid'] == 0 and actual_permission['env_access']
    stats = []
    for name in ['config.json','model.safetensors','tokenizer.json','generation_config.json','tokenizer_config.json']:
        path = ROOT/'models/gemma-4-31b-it-qat-w4a16-ct'/name; s = path.stat()
        stats.append(dict(path=str(path),UID=s.st_uid,GID=s.st_gid,mode=oct(stat.S_IMODE(s.st_mode)),bytes=s.st_size,
                          scope='Current stat only; no model/tokenizer payload read or permission change.'))
    actual_create = next(c['argv'] for c in parent['calls'] if c['argv'][:2] == ['docker','create'])
    worker_src = H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v2.py'
    worker_source = read(worker_src)[1]
    assert worker_source['sha256'] == '15768f8668f0345cc7e3605b880a334a1732998cd78ada1a879fea65a82ceb82'
    record = dict(schema='baseline32k_unsloth_large_parallel_readout_v2',created_UTC=datetime.now(timezone.utc).isoformat(),
        passed_readout=True,source_review_passed=True,source_code_blockers=[],dispatch_allowed=False,
        closed_attempt=dict(queue=queue_ref,parent=parent_ref,worker=worker_ref,outer_exit_code=1,parent_seconds=parent['seconds'],inside_seconds=result['seconds'],
            stage=result['stage'],error=result['error'],actual_global_step=result.get('actual_global_step'),optimizer_callbacks=0,verified_genuine_GRPO_updates=0,
            reference_closed=True,owned_consumer_removed=parent.get('owned_consumer_removed'),cleanup_error=parent.get('cleanup_error'),
            actual_queue_ingress=parent.get('queue_ingress'),actual_CPU_ids=result.get('actual_CPU_ids')),
        first_cause='Capabilityless container UID0 with only supplementary GID1000 cannot read UID1000 owner-only mode0700 native input files. The first failure is native_metadata reading config.json, before model/load/kernel/map/cache/GRPO execution.',
        observed_permissions=stats,old_launch=dict(user_flag_present='--user' in actual_create,cap_drop=actual_create[actual_create.index('--cap-drop')+1],group_add=actual_create[actual_create.index('--group-add')+1]),
        earned_stage=dict(actual_runtime_version_and_source_gate_passed='runtime_identity' in result,weight_and_tokenizer_stat_checks_reached_before_config_read=True,
            packed_model_load=None,GPU_kernel=None,device_map=None,cache_class=None,cache_shapes=None,KV_payload_bytes=None,learner_gradient=None),
        repaired_parent_source_review=dict(parent=new_ref,original_parent=old_ref,worker_unchanged=worker_source,
            exact_allowed_source_inverse=True,queue_ingress_source_and_AST_unchanged=True,
            actual_command_AST_executed_RAM_only=True,only_added_capability='DAC_READ_SEARCH',drop_ALL_preserved=True,
            actual_inspect_assert_accepts_exact_capability=True,negative_inspect_cases_rejected=rejected,
            readonly_mounts_CPU_exact_assignment_four_lease_UUID_deadlines_owned_cleanup_unchanged=True,
            unchanged_worker_ROOT_flag='BASELINE32K_UNSLOTH_LARGE_SHARDED_V2_ROOT_ALLOWED',permission_proof=permission_ref,
            root_CPU_probe='Actual no-GPU runc probe reads exact native config under CapEff/CapBnd0x4; no input chmod or environment package changes. Root remains responsible for fresh admission/owner/lease/source/stat checks.'),
        next_decision='Fresh parent3 changes only ownership/output identity and narrow read permission. Reuse frozen worker2/PREP2 and original input identities; actual packed import/load/SM120/placement/cache-fit and nonzero genuine update are still the next diagnostic outcomes. No cache arithmetic change or blind full-training rerun.',
        predictions=dict(full_history_cache_bytes_at_G2_L32768=59055800320,rolling_cache_bytes_at_G2_L32768=7046430720,scope='Conditional source formulas only; this pre-load failure supplies no actual cache or capacity evidence.'),
        qualification=dict(concurrent_isolated_performance=False,complete_GRPO_cycle=False,genuine_update=False,MFU=None,DRAM_bandwidth=None,PCIe_bandwidth=None,numerical=False,quality=False),
        execution_scope=dict(CPU=45,no_framework_GPU_Docker_AP_queue_Git_network_calls=True,no_model_tensor_DSO_payload_reads=True,source_stat_closed_metadata_only=True,seconds=time.monotonic()-began),
        reader_source=read(Path(__file__).resolve())[1])
    raw=json.dumps(record,indent=2,allow_nan=False)+'\n';OUT.write_text(raw)
    print(json.dumps(dict(path=str(OUT),bytes=len(raw.encode()),sha256=hashlib.sha256(raw.encode()).hexdigest(),source_review_passed=True,blockers=[])))


if __name__=='__main__':
    main()
