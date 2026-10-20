"""Prepare one witnessed native MTP2 screen from the current valid MTP4 configuration."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import socket
import sys
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
CODE = ROOT/'benchmarks/training_perf'
PRIOR = BASE/'preparation/native_prefill32768_graph640_mem97_wm3_fd_v583'
PREP = BASE/'preparation/native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache')
sys.path.insert(0,str(CODE))
from gpu_queue import validate
from inference_adk_qat_mtp_adk import validate_inputs
from inference_adk_qat_mtp2_fd_adk import native_entry_tree,validate_joint


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


def derive(source,target,replacements):
    original = source.read_text()
    text,edits,description = original,[],[]
    for before,after in replacements:
        parts = text.split(before)
        assert len(parts)>1,before
        result,positions = parts[0],[]
        for part in parts[1:]:
            positions.append(len(result))
            result += after+part
        text = result
        edits.append((before,after,positions))
        description.append(dict(before=before,after=after,count=len(positions)))
    inverse = text
    for before,after,positions in reversed(edits):
        for position in reversed(positions):
            assert inverse[position:position+len(after)]==after
            inverse = inverse[:position]+before+inverse[position+len(after):]
    assert inverse==original
    compile(text,str(target),'exec')
    with target.open('x') as stream:
        stream.write(text)
    return dict(source=str(source),source_sha256=sha(source),target=str(target),target_sha256=sha(target),
                exact_source_inverse=True,replacements=description)


if __name__=='__main__':
    old_spec,old_job = read(PRIOR/'run_spec.json'),read(PRIOR/'job.json')
    closed = read(PRIOR/'closed_audit_v583.json')
    assert closed['valid_short_screen'] and not any(closed['campaign_preemptions_by_rank'].values())
    assert not closed['full_campaign_context_failures'] and not closed['metrics']['campaign_task_errors']
    for path,digest in old_job['source_sha256'].items():
        assert sha(path)==digest,path
    witness_dir = BASE/'preparation/MTP2_M32_current_v502_cache'
    witness = witness_dir/'closed_audit_v502_cache.json'
    close_source = BASE/'preparation/close_MTP2_M32_v502_cache.py'
    retained = read(witness_dir/'complete_retention.json')
    assert retained['passed'] and retained['CPU_source_pins_verified']==48
    assert all(row['native_drafts']==2 and row['compared_cases']==5 and row['reconciled_responses']==10
               for row in retained['per_architecture'])
    PREP.mkdir(exist_ok=True); RUNTIME.mkdir(exist_ok=True)
    prepared = RUNTIME/'prepared'; prepared.mkdir(exist_ok=True)
    for name,digest in old_spec['prepared_sources_sha256'].items():
        source = PRIOR/'prepared_sources'/name
        assert sha(source)==digest
        target = prepared/name; target.parent.mkdir(parents=True,exist_ok=True)
        if name=='run-config.json':
            continue
        if target.exists():
            assert sha(target)==digest,target
        else:
            shutil.copyfile(source,target)
    original = read(PRIOR/'prepared_sources/run-config.json'); config = deepcopy(original)
    flags = config['vllm_extra_args']
    position = flags.index('--speculative-config')+1
    original_speculation = flags[position]
    speculation = json.loads(original_speculation)
    assert speculation==dict(method='mtp',model='/assistant',num_speculative_tokens=4,
                             quantization=None,rejection_sample_method='standard')
    speculation['num_speculative_tokens']=2
    flags[position]=json.dumps(speculation)
    scheduler_position = flags.index('--scheduler-cls')+1
    assert flags[scheduler_position]=='inference_adk_qat_mtp_scheduler.Mtp4ObservedScheduler'
    flags[scheduler_position]='inference_adk_qat_mtp_scheduler.MtpObservedScheduler'
    assert config['gpu_memory_utilization']==.97
    assert flags[flags.index('--max-num-batched-tokens')+1]=='32768'
    assert flags[flags.index('--watermark')+1]=='0.03'
    initial = BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial)=='6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state = RUNTIME/'compaction_state'; state.mkdir(exist_ok=True)
    if (state/'state.json').exists():
        assert sha(state/'state.json')==sha(initial)
    else:
        shutil.copyfile(initial,state/'state.json')
    config.update(port=22464,compaction_state_dir=str(state))
    inverse = deepcopy(config)
    inverse['vllm_extra_args'][position]=original_speculation
    inverse['vllm_extra_args'][scheduler_position]=original['vllm_extra_args'][scheduler_position]
    inverse.update({key:original[key] for key in ('port','compaction_state_dir')})
    assert inverse==original
    payload = json.dumps(config,indent=2)+'\n'
    if (prepared/'run-config.json').exists():
        assert (prepared/'run-config.json').read_text()==payload
    else:
        (prepared/'run-config.json').write_text(payload)
    hashes = {name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name]!=old_spec['prepared_sources_sha256'][name]}=={'run-config.json'}
    if (PREP/'prepared_sources').exists():
        assert all(sha(PREP/'prepared_sources'/name)==digest for name,digest in hashes.items())
    else:
        shutil.copytree(prepared,PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Exact small frozen source archive.\n!prepared_sources/submission.zip\n')
    native2 = BASE/'preparation/mtp_committed_positions_v255/closed_audit.json'
    spec = deepcopy(old_spec)
    spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,
        records=str(BASE/'runs_native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'),
        mtp_committed_witness=str(native2),mtp_committed_witness_sha256=sha(native2),
        joint_MTP2_M32_witness=str(witness),joint_MTP2_M32_witness_sha256=sha(witness),
        joint_MTP2_M32_closure_source=str(close_source),joint_MTP2_M32_closure_sha256=sha(close_source),
        shared_git_entry_source_sha256=sha(CODE/'inference_adk_qat_shared_git_adk.py'))
    validate_inputs(spec,draft_tokens=2)
    validate_joint(spec)
    tree,_ = native_entry_tree(spec['shared_git_entry_source_sha256'])
    call = next(node for node in ast.walk(tree) if isinstance(node,ast.Call)
                and isinstance(node.func,ast.Name) and node.func.id=='main')
    selected=[]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.Expr(deepcopy(call))],type_ignores=[])),
                 '<actual-matching-native-entry>','exec'),dict(main=lambda **kwargs:selected.append(kwargs)))
    assert selected==[dict(draft_tokens=2)]
    fake = types.ModuleType('adk_submission'); fake.VllmConfig=lambda **kwargs:kwargs
    class Server:
        def __init__(self,config,**kwargs): self.config=config
        def build_cmd(self): return ['/usr/bin/python3','-m','vllm.entrypoints.openai.api_server']
    fake.VllmServer=Server
    fake.discover_adapters=lambda *args,**kwargs:types.SimpleNamespace(adapters={})
    swe=types.ModuleType('swegemma.config'); swe.ALLOWED_ADAPTER_EXTENSIONS=()
    node=next(node for node in ast.parse((prepared/'runtime.py').read_text()).body
              if isinstance(node,ast.FunctionDef) and node.name=='server_objects')
    namespace=dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<frozen-server-binding>','exec'),namespace)
    with patch.dict(sys.modules,{'adk_submission':fake,'swegemma.config':swe}):
        old_server,_=namespace['server_objects'](original)
        new_server,_=namespace['server_objects'](config)
    bound=deepcopy(new_server.config)
    actual_speculation_position = bound['extra_args'].index('--speculative-config')+1
    assert json.loads(bound['extra_args'][actual_speculation_position])==speculation
    bound['extra_args']=old_server.config['extra_args']
    if 'port' in bound:
        bound['port']=old_server.config['port']
    assert bound==old_server.config
    probes=[]
    try:
        for port in range(22464,22470):
            probe=socket.socket(); probe.bind(('127.0.0.1',port)); probes.append(probe)
    finally:
        for probe in probes:probe.close()
    assert shutil.disk_usage(RUNTIME).free>=64*2**30
    policy=('NativeMTP2 from the validP32768/CG640/.97KV/watermark.03 control. Same QAT/BF16 target, '
        'BF16 assistant, standard verifier, M32/local2D/current guardedq5, TP1/PP1/DP6/API6/B128/768lanes, '
        'setup16/26CPU/200GiBDocker/4096FD and32Kceiling. All34 executable/helper files and original14K '
        'initial state unchanged; only native speculative depth4->2, matching existing scheduler/caller '
        'and required witnesses plus namespaces differ. No task-weight, sampling/stopping, precision '
        'or numerical/error/work/quality guard change.')
    decision=('Current best47.5678-47.7777% is below50%. Native drafting/verification have real costs; '
        'late accepted positions are not free. Test one supported two-draft configuration, with all '
        'other current-best controls fixed, after both fresh current-policy witnesses match all five '
        'native emitted-ID/stop cases and independently reconcile20responses. Original two-draft native '
        'committed-position witness also remains required. Source-bound shared-Git caller selects2 '
        'through the existing native API; all original seed/input/descriptor guards remain. Historical '
        '26%MTP2result has different load/source/host controls and is not a current speed forecast.')
    limits=('One exclusiveGPUs0-5 screen,26CPU/208GiBqueue/200GiBDocker/1800swhole,480warmup/120measured. '
        'Original64/16GiBdisk, capacity/preemption/context/task/error/retention gates remain. GPU6and '
        'other services excluded. Track usefulMFU, native-step and completed-call prefill/generation, '
        'power/energy and DRAM/PCIe over the same120s. No600s/alltenminute>50%, uniformfull32K, '
        'population task-quality or equivalent-quality whole-job cost claim.')
    spec['user_policy']=policy+decision+limits
    write(PREP/'run_spec.json',spec)
    compilation=read(PRIOR/'CPU_preparation.json')['compilation_config']
    write(PREP/'CPU_preparation.json',dict(passed=True,configuration_exact_inverse=True,
        unchanged_executable_helper_files=len(hashes)-1,initial_state_sha256=sha(initial),
        native_depth=2,native_entry_exact_original_AST_inverse=True,matching_native_position_witness=True,
        matching_current_policy_witness_sha256=sha(witness),frozen_server_binding_forwarding_passed=True,
        external_ADK_construction_mocked=True,compilation_config=compilation,
        graph_memory_watermark_and_task_controls_unchanged=True,
        scope='Source/config/binding and actual existing nativeMTP2 input validation only. Four matching-entry '
              'unit tests already passed; original descriptor function reused. No model/GPU performance or '
              'quality qualification. Native graph/runtime and all-six strict work checks remain required.'))
    write(PREP/'contract.json',dict(policy=policy,decision=decision,cost_and_limits=limits))
    (PREP/'README.md').write_text('# Native two-draft current-control short screen\n\n'+decision+'\n\n'+policy+'\n\n'+limits+'\n')
    old_kind='native_prefill32768_graph640_mem97_wm3_fd'
    new_kind='native_MTP2_P32768_CG640_mem97_wm3_fd'
    extra_guard="""    validate_joint(prepared_spec)
    expected_speculation = dict(method='mtp', model='/assistant', num_speculative_tokens=2,
        quantization=None, rejection_sample_method='standard')
    assert json.loads(flags[flags.index('--speculative-config')+1]) == expected_speculation
    assert json.loads(command[command.index('--speculative-config')+1]) == expected_speculation
    assert flags[flags.index('--scheduler-cls')+1] == 'inference_adk_qat_mtp_scheduler.MtpObservedScheduler'
    binding = read(job/'native_entry_binding.json')
    assert binding['selected_native_draft_tokens'] == 2 and binding['exact_original_AST_inverse']
    assert binding['matching_joint_witness_verified'] and binding['descriptor_admit_function_reused']
    assert binding['original_source_sha256'] == prepared_spec['shared_git_entry_source_sha256']
    shutil.copyfile(job/'native_entry_binding.json', record/'native_entry_binding.json')
    result['actual_native_MTP_depth'] = 2
    result['actual_native_entry_binding'] = binding
"""
    common=[('MTP4','MTP2'),("'mtp4'","'mtp2'"),(old_kind,new_kind),
        ("'583'","'502_cache'"),
        ('retain_and_audit_v583_gpu.py','retain_and_audit_v502_mtp2_gpu.py'),('_v583','_v502_cache'),
        ('from inference_adk_qat_mtp_metrics import native_counter_evidence',
         'from inference_adk_qat_mtp_metrics import native_counter_evidence\nfrom inference_adk_qat_mtp2_fd_adk import validate_joint'),
        ("    result['actual_native_token_budget'] = 32768\n",extra_guard+"    result['actual_native_token_budget'] = 32768\n")]
    positive=BASE/'preparation/retain_and_audit_v502_mtp2.py'
    rejection=BASE/'preparation/retain_and_audit_v502_mtp2_rejection.py'
    gpu_helper=BASE/'preparation/retain_and_audit_v502_mtp2_gpu.py'
    derivations=[derive(BASE/'preparation/retain_and_audit_v583.py',positive,common)]
    rejection_common=[row for row in common if row[0]!='retain_and_audit_v583_gpu.py']
    derivations.append(derive(BASE/'preparation/retain_and_audit_v583_rejection.py',rejection,rejection_common))
    derivations.append(derive(BASE/'preparation/retain_and_audit_v583_gpu.py',gpu_helper,[
        (old_kind,new_kind),('_v583','_v502_cache')]))
    write(PREP/'closure_derivation.json',dict(passed=True,exact_source_inverses=derivations,
        positive_original_work_and_zero_campaign_preemption_context_task_guards_preserved=True,
        native_MTP_depth_and_matching_witness_checks_added=True,rejection_requires_original_invalid_ledger=True,
        no_numerical_quality_or_work_tolerance_change=True))
    wrapper=CODE/'inference_adk_qat_mtp2_fd_adk.py'
    sources=[Path(__file__),wrapper,CODE/'test_inference_adk_qat_mtp2_fd_adk.py',
        CODE/'inference_adk_qat_fd_run.py',CODE/'inference_adk_qat_shared_git_adk.py',
        CODE/'inference_adk_qat_mtp_adk.py',witness,close_source,witness_dir/'complete_retention.json',
        witness_dir/'CPU_regression.json',witness_dir/'CPU_regression.log',native2,
        PRIOR/'closed_audit_v583.json',positive,rejection,gpu_helper]
    sources += [path for path in PREP.rglob('*') if path.is_file()]
    pins={**old_job['source_sha256'],**{str(path):sha(path) for path in sources}}
    job=deepcopy(old_job)
    job.update(label='adk-e2b-qat-native-MTP2-P32768-CG640-mem97-wm3-20261020-v502-cache',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(wrapper),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256=pins,decision=decision+policy+limits)
    validate(job)
    write(PREP/'job.json',job)
    for source,filename,label in [(positive,'closure_job.json','closure'),(rejection,'rejection_job.json','rejection')]:
        audit_job=deepcopy(read(PRIOR/'closure_job.json'))
        audit_job.update(label=f'adk-e2b-qat-current-MTP2-{label}-CPU-20261020-v502-cache',
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_retention_run.py'),
                     '--script',str(source),'--output','{output}'],
            source_sha256={**read(PRIOR/'closure_job.json')['source_sha256'],**pins,
                str(PREP/'job.json'):sha(PREP/'job.json')},
            decision='CPU2/8GiB/300s after terminal matchingMTP2only. Original strict success/rejection '
                'and all-six conservation gates preserved; actual two-draft CLI/caller and fresh joint '
                'witness/source checks added. Separate invalid-ledger path cannot promote MFU or run '
                'the positive per-GPU helper. Preserve every attempt; no GPU or quality tolerance change.')
        validate(audit_job)
        write(PREP/filename,audit_job)
    print(json.dumps(dict(prepared=True,source_pins=len(pins),unchanged_helpers=len(hashes)-1,
        exact_config_inverse=True,matching_native_MTP2_witnesses=True,GPU_enqueued=False)))
