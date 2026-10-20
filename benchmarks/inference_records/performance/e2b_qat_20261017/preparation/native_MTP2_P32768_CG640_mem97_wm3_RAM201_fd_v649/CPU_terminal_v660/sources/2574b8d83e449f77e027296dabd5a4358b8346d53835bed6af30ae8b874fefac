"""Freeze strict success and failure retention before the memory-only GPU screen."""
from copy import deepcopy
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'
PRIOR=HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    before='native_MTP2_P32768_CG640_mem97_wm3_fd'
    after='native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd'
    target=HERE/'retain_and_audit_RAM201_v650.py'
    gpu=HERE/'retain_and_audit_RAM201_gpu_v650.py'
    failure=HERE/'retain_RAM201_failure_v651.py'
    common=[(before,after),("'502_cache'","'649'"),('_v502_cache','_v649'),
            ('retain_and_audit_v502_mtp2_gpu.py',gpu.name)]
    cache='''    from inference_adk_prefix_cache_readout import summarize as prefix_cache_summary
    cache=prefix_cache_summary(rows(run/'performance/server_metrics.jsonl'),begin,end)
    assert cache['APC_enabled_all_six']
    write(prep/'APC_audit_v650.json',cache)
    result['prefix_cache']=cache
'''
    proof=helper.derive(HERE/'retain_and_audit_v502_mtp2.py',target,common+[
        ("    assert actual_config['memory_gib'] == 200",
         "    assert actual_config['memory_gib'] == 201\n"
         "    assert all(int(row['memory_max'])==201*2**30 for row in hosts)\n"
         "    assert manifest['max_ram_gib']==208 and manifest['cpu_threads']==26\n"
         "    result['actual_Docker_memory_GiB']=201"),
        ("    write(prep/'closed_audit_v649.json', result)",cache+"    write(prep/'closed_audit_v649.json', result)")])
    gpu_proof=helper.derive(HERE/'retain_and_audit_v502_mtp2_gpu.py',gpu,[common[0],common[2]])
    failure_proof=helper.derive(HERE/'retain_and_audit_v612_node_failure.py',failure,[
        ('native_MTP2_graphnode_nsys5_fd_v608',after+'_v649'),
        ('closed_failure_v612.json','closed_failure_v651.json'),
        ('retain_and_audit_v608_node_profile.py',target.name)])
    helper.write(PREP/'closure_derivation_v650.json',dict(passed=True,success=proof,
        per_gpu=gpu_proof,failure=failure_proof,
        original_native_witness_source_work_hardware_context_preemption_task_guards_preserved=True,
        uniform128_first_offer_audit_unchanged=True,APC_enabled_all_six_required=True,
        actual_cgroup_memory_cap_GiB=201,queue_memory_GiB=208,
        scope='Only explicit Docker memory guard200->201 and fresh namespaces change; '
              'all original numerical/work/error/quality gates remain. Extra actual cgroup '
              'memory-cap readback and APC checks cannot repair invalid work. No GPU successor.'))
    gpu_job=helper.read(PREP/'job.json');old=helper.read(PRIOR/'closure_job.json')
    sources={**old['source_sha256'],**gpu_job['source_sha256']}
    extra=[Path(__file__),target,gpu,failure,PREP/'job.json',PREP/'headroom_derivation_v649.json',
        PREP/'closure_derivation_v650.json',ROOT/'benchmarks/training_perf/inference_adk_prefix_cache_readout.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_prefix_cache_readout.py']
    sources.update({str(path):helper.sha(path) for path in extra})
    for version,script,kind in [('650',target,'closure'),('651',failure,'failure')]:
        job=deepcopy(old);command=list(job['command']);command[command.index('--script')+1]=str(script)
        job.update(label=f'adk-e2b-qat-MTP2-hostRAM201-{kind}-CPU-20261020-v{version}',
            command=command,source_sha256=sources,
            decision='CPU2/8GiB/300s after terminal GPU649. Original strict native source/witness/'
              'work/seed/first-offer/context/task/preemption and all-six conservation. Verify201GiB '
              'cgroup cap inside unchanged208GiBqueue/26CPU and mandatory all-six APC. Separate '
              'failure retention cannot qualify MFU or run positive conservation. No GPU, cleanup '
              'or quality-margin change.')
        helper.write(PREP/(kind+'_job_v'+version+'.json'),job)
    print(__import__('json').dumps(dict(prepared=True,closure_source_pins=len(sources),GPU_enqueued=False)))
