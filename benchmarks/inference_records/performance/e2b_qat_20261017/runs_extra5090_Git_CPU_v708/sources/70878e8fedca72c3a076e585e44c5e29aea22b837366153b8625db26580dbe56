"""Prepare the exact816-lane/APC audit and exercise both real dispatch paths."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=HERE/'native_MTP2_extra5090_144_128_fd_v668'
PRIOR=HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    before='native_MTP2_P32768_CG640_mem97_wm3_fd';after='native_MTP2_extra5090_144_128_fd'
    target=HERE/'retain_and_audit_v670_extra5090.py';gpu=HERE/'retain_and_audit_v670_extra5090_gpu.py'
    failure=HERE/'retain_and_audit_v671_extra5090_failure.py'
    common=[(before,after),("'502_cache'","'668'"),('_v502_cache','_v668'),
            ('retain_and_audit_v502_mtp2_gpu.py',gpu.name)]
    allocation='''    expected_batches=[144,144,128,128,128,144]
    assert prepared_spec['batch_size_per_gpu']==144 and prepared_spec['batch_sizes_per_gpu']==expected_batches
    assert actual_config['selected_batches']==expected_batches and sum(expected_batches)==816
    assert flags[flags.index('--max-num-seqs')+1]==command[command.index('--max-num-seqs')+1]=='144'
    result['actual_actor_batches']=expected_batches
'''
    cache='''    from inference_adk_prefix_cache_readout import summarize as prefix_cache_summary
    cache=prefix_cache_summary(rows(run/'performance/server_metrics.jsonl'),begin,end)
    assert cache['APC_enabled_all_six']
    write(prep/'APC_audit_v670.json',cache)
    result['prefix_cache']=cache
'''
    proof=helper.derive(HERE/'retain_and_audit_v502_mtp2.py',target,common+[
        ("descriptor['actor_lanes'] == 768 and descriptor['descriptor_demand_bound'] == 2560",
         "descriptor['actor_lanes'] == 816 and descriptor['descriptor_demand_bound'] == 2704"),
        ('from inference_adk_qat_initial_load_audit import run as offered_load',
         'from inference_adk_qat_extra5090_load_audit import run as offered_load'),
        ("    command = actual_server['server_command']\n","    command = actual_server['server_command']\n"+allocation),
        ("    write(prep/'closed_audit_v668.json', result)",cache+"    write(prep/'closed_audit_v668.json', result)")])
    gpu_proof=helper.derive(HERE/'retain_and_audit_v502_mtp2_gpu.py',gpu,[common[0],common[2]])
    failure_proof=helper.derive(HERE/'retain_and_audit_v612_node_failure.py',failure,[
        ('native_MTP2_graphnode_nsys5_fd_v608',after+'_v668'),
        ('closed_failure_v612.json','closed_failure_v671.json'),
        ('retain_and_audit_v608_node_profile.py',target.name)])
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    import inference_adk_qat_retention_run as launcher
    from gpu_queue import validate
    with tempfile.TemporaryDirectory(dir='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/extra5090_CPU_v668') as temporary:
        root=Path(temporary);record=root/'record';record.mkdir()
        for name in ('episode_evidence_index.json','context_occupancy_audit.json'):(record/name).write_text('{}\n')
        audit=SimpleNamespace(RUN=root/'not-executed',RECORD=record)
        for index,script in enumerate((target,failure)):
            with patch.object(launcher.runpy,'run_path',return_value=dict(audit=audit)) as delegate:
                launcher.run(script,root/str(index))
            delegate.assert_called_once_with(str(script),run_name='__main__')
            assert (root/str(index)/'completion.json').is_file()
    helper.write(PREP/'closure_derivation_v670.json',dict(passed=True,positive=proof,per_gpu=gpu_proof,
        failure=failure_proof,actual_dispatch_paths_passed=2,audit_execution_mocked=True,
        expected_actor_batches=[144,144,128,128,128,144],global_lanes=816,APC_required_all_six=True,
        original_source_work_witness_hardware_context_preemption_task_quality_guards_preserved=True))
    footprint=helper.read(HERE/'fork_client_footprint_v648/readout.json')
    snapshot=helper.read(HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649/outside_container_memory_sample_v656.json')
    projected=snapshot['outside_container_PSS_GiB']*816/snapshot['actor_RPC_clients']
    assert projected<6.5 and 8-projected>1.5
    helper.write(PREP/'headroom_plan_v670.json',dict(passed=True,queue_memory_GiB=208,container_memory_GiB=200,
        outside_margin_GiB=8,scaled_client_private_dirty_GiB=max(footprint['scaled_private_dirty_GiB_at_768'])*816/768,
        projected_outside_PSS_GiB=projected,remaining_planning_margin_GiB=8-projected,
        scope='Conservative whole-snapshot linear planning from the actual767-client warmup readout. '
              'Not a measured816-client peak or CPU/performance forecast. Actual resource/lease '
              'checks and original runtime safeguards remain required.'))
    gpu_job=helper.read(PREP/'job.json');old=helper.read(PRIOR/'closure_job.json')
    extras=[Path(__file__),target,gpu,failure,PREP/'job.json',PREP/'extra_offer_derivation_v668.json',
        PREP/'CPU_extra_load_tests_v668.txt',PREP/'closure_derivation_v670.json',PREP/'headroom_plan_v670.json',
        ROOT/'benchmarks/training_perf/inference_adk_qat_extra5090_load_audit.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_qat_extra5090_load_audit.py',
        ROOT/'benchmarks/training_perf/inference_adk_prefix_cache_readout.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_prefix_cache_readout.py']
    sources={**old['source_sha256'],**gpu_job['source_sha256'],**{str(path):helper.sha(path) for path in extras}}
    for version,kind,script in [('670','closure',target),('671','failure',failure)]:
        job=deepcopy(old);command=list(job['command']);command[command.index('--script')+1]=str(script)
        job.update(label=f'adk-e2b-qat-MTP2-extra5090-144-128-{kind}-CPU-20261020-v{version}',command=command,
            source_sha256=sources,decision='CPU2/8GiB/300s after terminal GPU668. Original strict '
                'native/source/witness/work/hardware/seed/context/task/preemption and per-GPU '
                'conservation gates; exact816-lane first offers, actual144maximum/actor vector '
                'and all-six APC. Separate forensic path cannot qualify MFU. No quality-margin change.')
        validate(job);helper.write(PREP/(kind+'_job_v'+version+'.json'),job)
    print(json.dumps(dict(prepared=True,CPU_load_regressions=4,actual_dispatch_paths=2,
                         closure_source_pins=len(sources),GPU_enqueued=False)))
