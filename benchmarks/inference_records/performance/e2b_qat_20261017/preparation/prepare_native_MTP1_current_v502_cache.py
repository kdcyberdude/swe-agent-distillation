"""Prepare one native-one-draft screen from the clean two-draft control."""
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

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
CODE=ROOT/'benchmarks/training_perf'
PRIOR=BASE/'preparation/native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'
PREP=BASE/'preparation/native_MTP1_P32768_CG640_mem97_wm3_fd_v502_cache'
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_MTP1_P32768_CG640_mem97_wm3_fd_v502_cache')
sys.path.insert(0,str(CODE))
from gpu_queue import validate
from inference_adk_qat_mtp1_adk import validate_inputs,validate_joint,native_entry_tree


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with Path(path).open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


def main():
    oldspec,oldjob=read(PRIOR/'run_spec.json'),read(PRIOR/'job.json')
    closed=read(PRIOR/'closed_audit_v502_cache.json')
    assert closed['valid_short_screen'] and not any(closed['campaign_preemptions_by_rank'].values())
    assert not closed['full_campaign_context_failures'] and not closed['metrics']['campaign_task_errors']
    for path,digest in oldjob['source_sha256'].items():assert sha(path)==digest,path
    model=BASE/'preparation/MTP1_M32_current_v502_cache'
    retained=read(model/'complete_retention.json')
    assert retained['passed'] and retained['CPU_source_pins_verified']==67
    assert all(r['native_drafts']==1 and r['compared_cases']==5 and r['reconciled_responses']==10
               for r in retained['per_architecture'])
    PREP.mkdir(exist_ok=False);RUNTIME.mkdir(exist_ok=False)
    prepared=RUNTIME/'prepared';prepared.mkdir()
    for name,digest in oldspec['prepared_sources_sha256'].items():
        source=PRIOR/'prepared_sources'/name;assert sha(source)==digest
        if name=='run-config.json':continue
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    observer='inference_adk_qat_mtp1_scheduler.py';shutil.copyfile(CODE/observer,prepared/observer)
    original=read(PRIOR/'prepared_sources/run-config.json');config=deepcopy(original)
    flags=config['vllm_extra_args'];position=flags.index('--speculative-config')+1
    before_speculation=flags[position];speculation=json.loads(before_speculation)
    assert speculation==dict(method='mtp',model='/assistant',num_speculative_tokens=2,
                             quantization=None,rejection_sample_method='standard')
    speculation['num_speculative_tokens']=1;flags[position]=json.dumps(speculation)
    scheduler=flags.index('--scheduler-cls')+1
    assert flags[scheduler]=='inference_adk_qat_mtp_scheduler.MtpObservedScheduler'
    flags[scheduler]='inference_adk_qat_mtp1_scheduler.Mtp1ObservedScheduler'
    initial=BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial)=='6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state=RUNTIME/'compaction_state';state.mkdir();shutil.copyfile(initial,state/'state.json')
    config.update(port=23744,compaction_state_dir=str(state))
    inverse=deepcopy(config);inverse['vllm_extra_args'][position]=before_speculation
    inverse['vllm_extra_args'][scheduler]=original['vllm_extra_args'][scheduler]
    inverse.update({key:original[key] for key in ('port','compaction_state_dir')});assert inverse==original
    write(prepared/'run-config.json',config)
    hashes={name:sha(prepared/name) for name in [*oldspec['prepared_sources_sha256'],observer]}
    assert {name for name in oldspec['prepared_sources_sha256'] if hashes[name]!=oldspec['prepared_sources_sha256'][name]}=={'run-config.json'}
    shutil.copytree(prepared,PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Exact frozen source archive.\n!prepared_sources/submission.zip\n')
    witness=model/'closed_audit_v502_cache.json';closure=BASE/'preparation/close_MTP1_M32_v502_cache.py'
    entry=CODE/'inference_adk_qat_mtp1_adk.py'
    spec=deepcopy(oldspec)
    for name in list(spec):
        if name.startswith(('joint_MTP2_M32','joint_MTP4_M32','mtp_committed_witness')):spec.pop(name)
    spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,step_observer_source=observer,
        records=str(BASE/'runs_native_MTP1_P32768_CG640_mem97_wm3_fd_v502_cache'),
        joint_MTP1_M32_witness=str(witness),joint_MTP1_M32_witness_sha256=sha(witness),
        joint_MTP1_M32_closure_source=str(closure),joint_MTP1_M32_closure_sha256=sha(closure),
        native_one_draft_entry_source_sha256=sha(entry))
    validate_inputs(spec)
    tree,_=native_entry_tree(spec['shared_git_entry_source_sha256'])
    call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='main')
    selected=[]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.Expr(deepcopy(call))],type_ignores=[])),
                 '<actual-native-one-draft-call>','exec'),dict(main=lambda **kwargs:selected.append(kwargs)))
    assert selected==[dict(draft_tokens=1)]
    fake=types.ModuleType('adk_submission');fake.VllmConfig=lambda **kwargs:kwargs
    class Server:
        def __init__(self,config,**kwargs):self.config=config
    fake.VllmServer=Server;fake.discover_adapters=lambda *a,**k:types.SimpleNamespace(adapters={})
    swe=types.ModuleType('swegemma.config');swe.ALLOWED_ADAPTER_EXTENSIONS=()
    node=next(n for n in ast.parse((prepared/'runtime.py').read_text()).body
              if isinstance(n,ast.FunctionDef) and n.name=='server_objects')
    namespace=dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual-frozen-server-binding>','exec'),namespace)
    with patch.dict(sys.modules,{'adk_submission':fake,'swegemma.config':swe}):
        before,_=namespace['server_objects'](original);after,_=namespace['server_objects'](config)
    actual=deepcopy(after.config)
    assert json.loads(actual['extra_args'][actual['extra_args'].index('--speculative-config')+1])==speculation
    actual['extra_args']=before.config['extra_args'];assert actual==before.config
    probes=[]
    try:
        for port in range(23744,23750):
            probe=socket.socket();probe.bind(('127.0.0.1',port));probes.append(probe)
    finally:
        for probe in probes:probe.close()
    assert shutil.disk_usage(RUNTIME).free>=64*2**30
    decision=('The clean nativeMTP2control is48.6593..48.9479% useful MFU. One draft removes a sequential '
        'native proposer step and changes target query packing, but its second-position opportunity cost '
        'requires more than27.21% round-cost saving under a conditional counter proxy. Measure instead '
        'of predicting a gain. Both actual native1/M32 five-case ID/stop and ten-response cache/cursor/FLOP '
        'witnesses pass with strict native1 source/runtime/sharing and original numerical controls. '
        'That paired proof contains the complete original native five-case position control; no old2/4 proof substitutes.')
    policy=('Only native depth2->1, matching separate scheduler/caller and one observer module plus fresh '
        'namespaces/ports differ from the clean two-draft control. Original QAT/BF16 target, BF16 assistant, '
        'standard verifier, V2/uni/async, APC, M32/local2D/q5, P32768/CG640/.97KV/watermark.03, '
        'TP1/PP1/DP6/API6/B128/768lanes, setup16/26CPU/200GiBDocker/FD4096 and exact14Kinitial state remain. '
        'No sampling/stopping/caps, canonical task IDs/weights, precision or work/error/quality margin change.')
    limits=('One exclusiveGPUs0-5 screen,26CPU/208GiBqueue/200GiBDocker/1800swhole,480warmup/120measured. '
        'Preserve64/16GiBdisk, capacity/zero-preemption/context/task/source/retention guards. APC must read '
        'enabled on all six engines; cached hits earn no executed-FLOP credit. Track same-window useful MFU, '
        'native-step and completed-call rates, power/energy and DRAM/PCIe. GPU6/other owners excluded; '
        'respect queue order. No600s/all-ten-minute>50%, uniform32K, frozen-benchmark quality or '
        'equivalent-quality whole-job-cost qualification follows from this short screen.')
    spec['user_policy']=decision+policy+limits;write(PREP/'run_spec.json',spec)
    cpu=deepcopy(read(PRIOR/'CPU_preparation.json'))
    cpu.update(configuration_exact_inverse=True,unchanged_executable_helper_files=len(oldspec['prepared_sources_sha256'])-1,
        added_observer=observer,native_depth=1,initial_state_sha256=sha(initial),
        actual_native_caller_bound_to_one=True,actual_native_import_bound_to_one=True,
        matching_native_position_and_M32_witnesses=True,matching_witness_sha256=sha(witness),
        frozen_server_binding_forwarding_passed=True,external_ADK_construction_mocked=True,
        scope='Source/config and actual binding proof only; fresh native1 model/position composition passed. '
              'Full DP6/graph performance, all-six actual runtime/counters, final quality and sustained MFU remain unqualified.')
    write(PREP/'CPU_preparation.json',cpu);write(PREP/'contract.json',dict(decision=decision,policy=policy,cost_and_limits=limits))
    (PREP/'README.md').write_text('# Native one-draft current-control short screen\n\n'+decision+'\n\n'+policy+'\n\n'+limits+'\n')
    ms=importlib.util.spec_from_file_location('native_depth_audit_derivation',BASE/'preparation/prepare_native_MTP2_current_v502_cache.py')
    module=importlib.util.module_from_spec(ms);ms.loader.exec_module(module)
    oldkind='native_MTP2_P32768_CG640_mem97_wm3_fd';newkind='native_MTP1_P32768_CG640_mem97_wm3_fd'
    common=[(oldkind,newkind),('MTP2','MTP1'),("'mtp2'","'mtp1'"),
        ('from inference_adk_qat_mtp2_fd_adk import validate_joint','from inference_adk_qat_mtp1_adk import validate_joint'),
        ('num_speculative_tokens=2','num_speculative_tokens=1'),
        ('inference_adk_qat_mtp_scheduler.MtpObservedScheduler','inference_adk_qat_mtp1_scheduler.Mtp1ObservedScheduler'),
        ("binding['selected_native_draft_tokens'] == 2","binding['selected_native_draft_tokens'] == 1"),
        ("result['actual_native_MTP_depth'] = 2","result['actual_native_MTP_depth'] = 1")]
    positive=BASE/'preparation/retain_and_audit_v502_mtp1.py'
    rejection=BASE/'preparation/retain_and_audit_v502_mtp1_rejection.py'
    gpu=BASE/'preparation/retain_and_audit_v502_mtp1_gpu.py'
    extra="""    assert binding['native_entry_import']=='inference_adk_qat_mtp1_adk.main'
    assert binding['native_one_draft_entry_source_sha256']==prepared_spec['native_one_draft_entry_source_sha256']
    from inference_adk_prefix_cache_readout import summarize as prefix_cache_summary
    cache=prefix_cache_summary(rows(run/'performance/server_metrics.jsonl'),begin,end)
    assert cache['APC_enabled_all_six']
    result['prefix_cache']=cache
"""
    derivations=[module.derive(BASE/'preparation/retain_and_audit_v502_mtp2.py',positive,
        common+[('retain_and_audit_v502_mtp2_gpu.py','retain_and_audit_v502_mtp1_gpu.py'),
                ("    result['actual_native_entry_binding'] = binding\n",extra+"    result['actual_native_entry_binding'] = binding\n")]),
        module.derive(BASE/'preparation/retain_and_audit_v502_mtp2_rejection.py',rejection,common),
        module.derive(BASE/'preparation/retain_and_audit_v502_mtp2_gpu.py',gpu,[(oldkind,newkind)])]
    write(PREP/'closure_derivation.json',dict(passed=True,exact_source_inverses=derivations,
        all_original_useful_work_hardware_source_context_task_preemption_guards_preserved=True,
        mandatory_actual_native_one_import_and_all_six_APC_checks_added=True))
    sources=[Path(__file__),entry,CODE/'test_inference_adk_qat_mtp1_adk.py',CODE/observer,
        CODE/'inference_adk_prefix_cache_readout.py',witness,closure,model/'complete_retention.json',
        model/'CPU_serving_guard_tests.json',model/'CPU_serving_guard_tests.log',model/'CPU_import.json',
        positive,rejection,gpu,*[p for p in PREP.rglob('*') if p.is_file()]]
    pins={**oldjob['source_sha256'],**{str(p):sha(p) for p in sources}}
    job=deepcopy(oldjob)
    job.update(label='adk-e2b-qat-native-MTP1-P32768-CG640-mem97-wm3-20261020-v502-cache',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(entry),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256=pins,decision=decision+policy+limits)
    validate(job);write(PREP/'job.json',job)
    for script,filename,kind in [(positive,'closure_job.json','closure'),(rejection,'rejection_job.json','rejection')]:
        audit=deepcopy(read(PRIOR/'closure_job.json'))
        audit.update(label=f'adk-e2b-qat-current-MTP1-{kind}-CPU-20261020-v502-cache',
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_retention_run.py'),
                '--script',str(script),'--output','{output}'],
            source_sha256={**read(PRIOR/'closure_job.json')['source_sha256'],**pins,str(PREP/'job.json'):sha(PREP/'job.json')},
            decision='CPU2/8GiB/300s after terminal matching native1 screen. Preserve all original success/rejection, '
                'six-rank conservation, source and zero-preemption/context/task/retention gates. Add matching native1 '
                'caller/import/position proof and actual all-six APC. Invalid-ledger rejection never promotes performance.')
        validate(audit);write(PREP/filename,audit)
    print(json.dumps(dict(prepared=True,source_pins=len(pins),old_helpers_unchanged=True,added_observer=1,
        exact_config_inverse=True,native_one_draft_model_qualified=True,GPU_enqueued=False)))


if __name__=='__main__':main()
