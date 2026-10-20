"""Prepare a guarded query3 short screen with the original quality gate pending."""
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
CODE = ROOT / 'benchmarks/training_perf'
PRIOR = BASE / 'preparation/native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'
PREP = BASE / 'preparation/native_MTP2_query3_diag2_fd_v502_cache'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_MTP2_query3_diag2_fd_v502_cache')
sys.path.insert(0, str(CODE))
from gpu_queue import validate
from inference_adk_qat_mtp_adk import validate_inputs
from inference_adk_qat_mtp2_fd_adk import validate_joint
from inference_adk_qat_query3_screen_adk import validate_diagnostic, PROTOCOL, WORKER


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


def main():
    original_spec, old_job = read(PRIOR/'run_spec.json'), read(PRIOR/'job.json')
    closed = read(PRIOR/'closed_audit_v502_cache.json')
    assert closed['valid_short_screen'] and not any(closed['campaign_preemptions_by_rank'].values())
    assert not closed['full_campaign_context_failures'] and not closed['metrics']['campaign_task_errors']
    for name, digest in old_job['source_sha256'].items():
        assert sha(name) == digest, name
    PREP.mkdir(exist_ok=False)
    RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME/'prepared'; prepared.mkdir()
    for name, digest in original_spec['prepared_sources_sha256'].items():
        source = PRIOR/'prepared_sources'/name
        assert sha(source) == digest
        if name == 'run-config.json':
            continue
        target = prepared/name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    additions = ['inference_adk_qat_query3_tile.py', 'inference_adk_qat_query3_policy.py',
                 'inference_adk_qat_mtp_query3_worker.py']
    for name in additions:
        shutil.copyfile(CODE/name, prepared/name)
    original = read(PRIOR/'prepared_sources/run-config.json')
    config = deepcopy(original)
    flags = config['vllm_extra_args']
    index = flags.index('--worker-extension-cls')+1
    assert flags[index] == 'inference_adk_qat_mtp_query5_worker.MtpQuery5WorkerExtension'
    flags[index] = WORKER
    initial = BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state = RUNTIME/'compaction_state'; state.mkdir(); shutil.copyfile(initial, state/'state.json')
    config.update(port=23664, compaction_state_dir=str(state))
    inverse = deepcopy(config)
    inverse['vllm_extra_args'][index] = original['vllm_extra_args'][index]
    inverse.update({key:original[key] for key in ('port', 'compaction_state_dir')})
    assert inverse == original
    write(prepared/'run-config.json', config)
    hashes = {name:sha(prepared/name) for name in [*original_spec['prepared_sources_sha256'], *additions]}
    assert {name for name in original_spec['prepared_sources_sha256']
            if hashes[name] != original_spec['prepared_sources_sha256'][name]} == {'run-config.json'}
    shutil.copytree(prepared, PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Exact frozen source archive.\n!prepared_sources/submission.zip\n')
    protocol = dict(protocol=PROTOCOL, quality_pending=True, historical_token_witness_passed=False,
        final_quality_protocol='frozen_benchmark_nonregression_v2',
        decision='Original guarded q3 operation ranges and both all120-context actual-input FP64 audits pass. '
            'The375-response token witnesses fail on both architectures; preserve that diagnostic. '
            'One prospective opt-in short performance screen can reject an unhelpful implementation before '
            'the much larger matched frozen-benchmark quality campaign. No token-equality or quality claim follows.',
        scope='Only replace the worker-extension CLI and add the exact3 q3 modules. Native MTP2/QAT/BF16/standard '
            'verifier, V2/uni/async, APC, original32K ceiling, P32768/CG640/.97/.03, M32/local2D/q5, '
            'TP1/PP1/DP6/API6/B128/768lanes, setup16/26CPU/200GiBDocker/FD4096 and14K state remain.',
        cost='ExclusiveGPUs0-5,26CPU/208GiBqueue/200GiBDocker/1800swhole,480warmup/120measured. '
            'Preserve queue order, all work/capacity/preemption/context/task/source/retention guards. '
            'Report same-window useful MFU, native-step and completed-call rates, power/energy, DRAM/PCIe and APC. '
            'No600s/alltenminute>50%, uniform32K occupancy, quality or equivalent-quality job-cost qualification.',
        numerical_scope='Actual inputs cover one selected120-context call per architecture with12123..12126 valid KV. '
            'Earlier operation cohorts cover original mixed and near32K shapes. None proves every model call or explains token differences.',
        original_thresholds=dict(normalized_RMS=.0078125, max_excess_over_reference_RMS=.0625,
                                 candidate_to_native_normalized_RMS=.015625))
    write(PREP/'protocol.json', protocol)
    (PREP/'README.md').write_text('# Guarded query3 performance diagnostic; quality pending\n\n'+
        protocol['decision']+'\n\n'+protocol['scope']+'\n\n'+protocol['cost']+'\n\n'+protocol['numerical_scope']+'\n\n'+
        'Upstream vLLM distinguishes hardware/batch numerical variation from standard-sampler algorithmic guarantees '+
        'and does not promise default output reproducibility. Those statements suggest possible causes, but do not '+
        'explain this pinned candidate or erase its failed token witness. We do not enable batch invariance or alter '+
        'the engine for this test. Final scores must follow the user-selected original frozen benchmark references. '+
        'Sources checked20October2026: [speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/#lossless-guarantees-of-speculative-decoding), '+
        '[reproducibility](https://docs.vllm.ai/en/latest/usage/reproducibility/), '+
        '[batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/).\n')
    actual = BASE/'preparation/query3_actual_inputs_v502_cache'
    evidence = dict(protocol=PREP/'protocol.json', actual_numeric=actual/'closed_actual_inputs_all_v3_v502_cache.json',
        retention=actual/'complete_actual_input_retention.json', git=actual/'complete_evidence_git_verification.json',
        failed_token_witness=BASE/'preparation/MTP2_M32_query3_v502_cache/closed_audit_v502_cache.json',
        shortlist=BASE/'preparation/query3_M32_range_v502_cache/shortlist_v502_cache.json',
        sm120_capture_recipe=actual/'sm120_job.json',sm89_capture_recipe=actual/'sm89_job.json',
        quality_decision=BASE/'preparation/quality_benchmark_nonregression_v631/user_decision.json')
    spec = deepcopy(original_spec)
    spec.update(prepared=str(prepared), prepared_sources_sha256=hashes,
        records=str(BASE/'runs_native_MTP2_query3_diag2_fd_v502_cache'),
        query3_diagnostic_evidence={name:dict(path=str(path),sha256=sha(path)) for name,path in evidence.items()},
        user_policy=' '.join(protocol[key] for key in ('decision','scope','cost','numerical_scope')))
    validate_inputs(spec, draft_tokens=2); validate_joint(spec)
    proof = validate_diagnostic(spec)
    write(PREP/'run_spec.json', spec)
    # Execute the real frozen ADK binding with only external constructors mocked.
    fake = types.ModuleType('adk_submission'); fake.VllmConfig=lambda **kwargs:kwargs
    class Server:
        def __init__(self, config, **kwargs): self.config=config
    fake.VllmServer=Server
    fake.discover_adapters=lambda *args, **kwargs:types.SimpleNamespace(adapters={})
    swe=types.ModuleType('swegemma.config'); swe.ALLOWED_ADAPTER_EXTENSIONS=()
    node=next(node for node in ast.parse((prepared/'runtime.py').read_text()).body
              if isinstance(node,ast.FunctionDef) and node.name=='server_objects')
    namespace=dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<frozen-server-binding>','exec'),namespace)
    with patch.dict(sys.modules,{'adk_submission':fake,'swegemma.config':swe}):
        old_server,_=namespace['server_objects'](original)
        new_server,_=namespace['server_objects'](config)
    bound=deepcopy(new_server.config)
    bound['extra_args'][bound['extra_args'].index('--worker-extension-cls')+1] = original['vllm_extra_args'][index]
    assert bound == old_server.config
    probes=[]
    try:
        for port in range(23664,23670):
            probe=socket.socket();probe.bind(('127.0.0.1',port));probes.append(probe)
    finally:
        for probe in probes:probe.close()
    assert shutil.disk_usage(RUNTIME).free >= 64*2**30
    cpu=deepcopy(read(PRIOR/'CPU_preparation.json'))
    cpu.update(configuration_exact_inverse=True, added_query3_modules=additions,
        original_helpers_unchanged=True, only_worker_extension_and_namespaces_differ=True,
        frozen_server_binding_forwarding_passed=True, external_ADK_construction_mocked=True,
        diagnostic_admission=proof, scope='CPU source/config/admission proof only. No model-graph, quality or performance promotion.')
    write(PREP/'CPU_preparation.json',cpu)
    template=BASE/'preparation/prepare_native_MTP2_current_v502_cache.py'
    module_spec=importlib.util.spec_from_file_location('original_MTP2_builder',template)
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    common=[('native_MTP2_P32768_CG640_mem97_wm3_fd','native_MTP2_query3_diag2_fd'),
        ('retain_and_audit_v502_mtp2','retain_and_audit_v502_q3diag2'),
        ('from inference_adk_qat_mtp2_fd_adk import validate_joint',
         'from inference_adk_qat_mtp2_fd_adk import validate_joint\nfrom inference_adk_qat_query3_screen_adk import validate_diagnostic'),
        ('    validate_joint(prepared_spec)\n','    validate_joint(prepared_spec)\n    validate_diagnostic(prepared_spec)\n')]
    q3_checks="""    admission = read(job/'query3_diagnostic_admission.json')
    assert admission == validate_diagnostic(prepared_spec)
    shutil.copyfile(job/'query3_diagnostic_admission.json',record/'query3_diagnostic_admission.json')
    q3_policies = [json.loads(line[line.index('{'):]) for line in native.read_text().splitlines()
                   if 'native_query3_reuse_policy' in line]
    assert len(q3_policies)==6 and {p['pid'] for p in q3_policies}=={p['pid'] for p in policies}
    shortlist3 = read(prep.parent/'query3_M32_range_v502_cache/shortlist_v502_cache.json')
    counts = {'(12, 0)':shortlist3['qualified_context_counts']['sm120'],
              '(8, 9)':shortlist3['qualified_context_counts']['sm89']}
    for policy in q3_policies:
        assert policy['default_enabled'] and policy['max_query_length']==3
        assert policy['qualified_context_counts']==counts
        assert policy['global_head_size']==512 and policy['query_heads']==8 and policy['KV_heads']==1
        assert policy['block_size']==16 and policy['query_tile']==32 and policy['num_warps']==4
        assert policy['helper_sha256']==prepared_spec['prepared_sources_sha256']['inference_adk_qat_query3_tile.py']
        assert policy['policy_source_sha256']==prepared_spec['prepared_sources_sha256']['inference_adk_qat_query3_policy.py']
        assert policy['source_sha256']==prepared_spec['prepared_sources_sha256']['inference_adk_qat_mtp_query3_worker.py']
        assert policy['selection_sha256']==sha(prep.parent/'query3_M32_range_v502_cache/shortlist_v502_cache.json')
    from inference_adk_prefix_cache_readout import summarize as prefix_cache_summary
    cache=prefix_cache_summary(rows(run/'performance/server_metrics.jsonl'),begin,end)
    assert cache['APC_enabled_all_six']
    result.update(query3_startup_policy_headers=q3_policies,query3_runtime_selection_counts_recorded=False,
                  query3_diagnostic_admission=admission,prefix_cache=cache,
                  historical_query3_token_gate_passed=False,query3_quality_pending=True)
"""
    positive=BASE/'preparation/retain_and_audit_v502_q3diag2.py'
    rejection=BASE/'preparation/retain_and_audit_v502_q3diag2_rejection.py'
    helper=BASE/'preparation/retain_and_audit_v502_q3diag2_gpu.py'
    changes=common+[
        ("prepared_spec['prepared_sources_sha256']['inference_adk_qat_query5_policy.py']",
         "prepared_spec['prepared_sources_sha256']['inference_adk_qat_query3_policy.py']"),
        ("prepared_spec['prepared_sources_sha256']['inference_adk_qat_mtp_query5_worker.py']",
         "prepared_spec['prepared_sources_sha256']['inference_adk_qat_mtp_query3_worker.py']"),
        ("    witness = Path(prepared_spec['query5_model_witness'])\n",q3_checks+"    witness = Path(prepared_spec['query5_model_witness'])\n")]
    derivations=[module.derive(BASE/'preparation/retain_and_audit_v502_mtp2.py',positive,changes),
        module.derive(BASE/'preparation/retain_and_audit_v502_mtp2_rejection.py',rejection,
            [item for item in common if item[0]!='retain_and_audit_v502_mtp2']),
        module.derive(BASE/'preparation/retain_and_audit_v502_mtp2_gpu.py',helper,[common[0]])]
    write(PREP/'closure_derivation.json',dict(exact_source_inverses=derivations,
        all_original_work_context_task_preemption_error_gates_preserved=True,
        added_actual_arithmetic_source_bridge_and_six_q3_headers=True,added_actual_APC_enabled_guard=True,
        no_quality_or_token_gate_promotion=True))
    wrapper=CODE/'inference_adk_qat_query3_screen_adk.py'
    sources=[Path(__file__),wrapper,CODE/'test_inference_adk_qat_query3_screen_adk.py',
        CODE/'inference_adk_qat_query3_actual_worker.py',CODE/'inference_adk_qat_query3_actual_capture.py',
        CODE/'inference_adk_qat_query3_actual_all_audit_v3.py',CODE/'inference_adk_prefix_cache_readout.py',
        positive,rejection,helper,*[CODE/name for name in additions],*evidence.values(),
        *[p for p in PREP.rglob('*') if p.is_file()]]
    pins={**old_job['source_sha256'],**{str(p):sha(p) for p in sources}}
    job=deepcopy(old_job)
    job.update(label='adk-e2b-qat-MTP2-q3-diagnostic2-P32768-CG640-mem97-wm3-20261020-v502-cache',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(wrapper),'--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256=pins,decision=spec['user_policy'])
    validate(job);write(PREP/'job.json',job)
    for source,filename,kind in [(positive,'closure_job.json','closure'),(rejection,'rejection_job.json','rejection')]:
        audit=deepcopy(read(PRIOR/'closure_job.json'))
        audit.update(label=f'adk-e2b-qat-MTP2-q3-diagnostic2-{kind}-CPU-20261020-v502-cache',
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_retention_run.py'),
                '--script',str(source),'--output','{output}'],
            source_sha256={**read(PRIOR/'closure_job.json')['source_sha256'],**pins,str(PREP/'job.json'):sha(PREP/'job.json')},
            decision='CPU2/8GiB/300s independent strict short-screen closure; original nativeMTP2 gates unchanged, '
                'with actual arithmetic/failed-token/quality-pending source bridge, all-six q3 headers and APC guards. '
                'Retain every attempt. The invalid-ledger rejection cannot promote performance or run the positive GPU helper.')
        validate(audit);write(PREP/filename,audit)
    print(json.dumps(dict(prepared=True,source_pins=len(pins),additional_helpers=3,
        old_helpers_unchanged=True,quality_pending=True,historical_token_witness_passed=False,GPU_enqueued=False)))


if __name__=='__main__':
    main()
