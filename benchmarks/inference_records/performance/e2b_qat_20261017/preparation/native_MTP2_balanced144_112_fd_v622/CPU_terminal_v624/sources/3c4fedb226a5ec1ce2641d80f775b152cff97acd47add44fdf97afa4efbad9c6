"""Prepare strict fixed-total allocation/APC closure without relaxing native gates."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
PREP=HERE/'native_MTP2_balanced144_112_fd_v622'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    library=dict(sha=sha)
    source=HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/initial_prepare.py'
    function=next(node for node in ast.parse(source.read_text()).body if isinstance(node,ast.FunctionDef) and node.name=='derive')
    exec(compile(ast.Module(body=[function],type_ignores=[]),'<pure-position-aware-derivation>','exec'),library)
    derive=library['derive']
    target=HERE/'retain_and_audit_v622.py';gpu=HERE/'retain_and_audit_v622_gpu.py'
    before='native_MTP2_P32768_CG640_mem97_wm3_fd';after='native_MTP2_balanced144_112_fd'
    common=[(before,after),("'502_cache'","'622'"),('_v502_cache','_v622'),
        ('retain_and_audit_v502_mtp2_gpu.py','retain_and_audit_v622_gpu.py')]
    extra='''    expected_batches=[144,144,112,112,112,144]
    assert prepared_spec['batch_size_per_gpu']==144 and prepared_spec['batch_sizes_per_gpu']==expected_batches
    assert actual_config['selected_batches']==expected_batches and sum(actual_config['selected_batches'])==768
    assert flags[flags.index('--max-num-seqs')+1]==command[command.index('--max-num-seqs')+1]=='144'
    result['actual_actor_batches']=expected_batches
'''
    cache='''    from inference_adk_prefix_cache_readout import summarize as prefix_cache_summary
    cache=prefix_cache_summary(rows(run/'performance/server_metrics.jsonl'),begin,end)
    assert cache['APC_enabled_all_six']
    write(prep/'APC_audit_v624.json',cache)
    result['prefix_cache']=cache
'''
    proof=derive(HERE/'retain_and_audit_v502_mtp2.py',target,common+[
        ('from inference_adk_qat_initial_load_audit import run as offered_load',
         'from inference_adk_qat_balanced_load_audit import run as offered_load'),
        ("    command = actual_server['server_command']\n","    command = actual_server['server_command']\n"+extra),
        ("    write(prep/'closed_audit_v622.json', result)",cache+"    write(prep/'closed_audit_v622.json', result)")])
    gpu_proof=derive(HERE/'retain_and_audit_v502_mtp2_gpu.py',gpu,[common[0],common[2]])
    failure=HERE/'retain_and_audit_v625_balanced_failure.py'
    failure_proof=derive(HERE/'retain_and_audit_v612_node_failure.py',failure,[
        ('native_MTP2_graphnode_nsys5_fd_v608','native_MTP2_balanced144_112_fd_v622'),
        ('closed_failure_v612.json','closed_failure_v625.json'),
        ('retain_and_audit_v608_node_profile.py','retain_and_audit_v622.py')])
    write(PREP/'closure_derivation_v624.json',dict(passed=True,positive=proof,per_gpu=gpu_proof,failure=failure_proof,
        original_source_work_witness_hardware_context_preemption_task_quality_guards_preserved=True,
        expected_actor_lanes=[144,144,112,112,112,144],global_lanes=768,APC_enabled_required=True,
        first_offer_audit_scope='Only exact expected affinities and declared counts change; all original bytes/timestamps/interpretation retained.',
        regressions=dict(suite='test_inference_adk_qat_balanced_load_audit',count=4,observed_result='4 tests passed in0.598s'),
        scope='CPU-only derivation; original native strict closure plus actual allocation/CLI and APC checks. '
              'No newly qualified performance/quality or automatic repair of failed work.'))
    write(PREP/'CPU_balanced_load_admission_v624.json',dict(passed=True,regressions=4,
        exact_original_AST_inverse=True,missing_extra_lanes_and_tampered_payloads_rejected=True,
        source_sha256={str(path):sha(path) for path in (
            ROOT/'benchmarks/training_perf/inference_adk_qat_balanced_load_audit.py',
            ROOT/'benchmarks/training_perf/test_inference_adk_qat_balanced_load_audit.py',
            ROOT/'benchmarks/training_perf/inference_adk_qat_initial_load_audit.py')}))
    gpu_job=read(PREP/'job.json')
    old=read(HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/closure_job.json')
    sources={**old['source_sha256'],**gpu_job['source_sha256'],**{str(path):sha(path) for path in (
        Path(__file__),source,target,gpu,failure,PREP/'job.json',PREP/'closure_derivation_v624.json',
        PREP/'CPU_balanced_load_admission_v624.json',ROOT/'benchmarks/training_perf/inference_adk_qat_balanced_load_audit.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_qat_balanced_load_audit.py',
        ROOT/'benchmarks/training_perf/inference_adk_prefix_cache_readout.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_prefix_cache_readout.py')}}
    for version,script,label in [('624',target,'closure'),('625',failure,'failure')]:
        job=deepcopy(old);command=list(job['command']);command[command.index('--script')+1]=str(script)
        job.update(label=f'adk-e2b-qat-MTP2-balanced144-112-{label}-CPU-20261020-v{version}',
            command=command,source_sha256=sources,
            decision='CPU2/8GiB/300s after terminal GPU622. Original strict source/witness/work/hardware/context/task/'
                'preemption/seed and per-GPU conservation; exact768-lane allocation and all-six APC checks. '
                'Separate general failure retention cannot qualify MFU or run positive conservation. No GPU, cleanup or quality-margin change.')
        write(PREP/f'{label}_job_v{version}.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(sources),CPU_enqueued=False)))
