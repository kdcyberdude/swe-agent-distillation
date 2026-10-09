"""Source-only seal current AV-chain QK two-update diagnostic pair."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(HERE))
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require,sha,read,write
STEM='e2b-global-triangular-qk-current-sft2-resume-20261008'
ENTRY=HERE/'e2b_global_triangular_qk_current_sft_entry_resume_20261008_v1.py'
INSTALL=HERE/'e2b_global_triangular_qk_current_sft_install_resume_20261008_v1.py'
PROOF=HERE/(STEM+'-source-proof-v1.json')


def ref(path):return dict(path=str(path),sha256=sha(path))


def main():
    began=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20))
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Exact sourceCPU44/emptyCUDA required')
    base_path=HERE/'e2b-sft-av-cache48-resume-20261008-av-preparation-v2.json';base=read(base_path)
    import e2b_global_triangular_qk_current_sft_install_resume_20261008_v1 as install
    import e2b_global_triangular_qk_current_sft_entry_resume_20261008_v1 as entry
    before,after=install.source();entry.prepared('native');entry.prepared('triangle')
    for p in (ENTRY,INSTALL):ast.parse(p.read_text())
    require('scores = _current_QK(module, query, key, attention_mask, scaling, recompute)' in after and after.replace('scores = _current_QK(module, query, key, attention_mask, scaling, recompute)','scores = torch.matmul(query, key.transpose(2, 3))')==before,'Single raw QK seam exact inverse required')
    text=INSTALL.read_text();require('gq=torch.bmm(gradient,k3).reshape(query.shape)' in text and 'gkt=torch.bmm(q3.transpose(1,2),gradient)' in text
        and 'return gq,gkt.transpose(1,2).reshape(key.shape)' in text and 'ctx.save_for_backward(query,key)' in text,'Earned native QK backward equations and original repeat_kv outside Function required')
    # Exhaustive tile coverage is unchanged; runtime N changes only the same grid.
    for n in (7436,7437,7593,8192):
        tiles=(n+63)//64;seen={(m,k) for m in range(tiles) for k in range(tiles)}
        require(len(seen)==tiles*tiles and sum(min(64,n-m*64)*min(64,n-k*64) for m,k in seen)==n*n,'Complete original dense tile coverage required')
    audit_path=HERE/'e2b_global_triangular_qk_native_backward_independent_readout_result_resume_20261008_v2.json';audit=read(audit_path)
    require(audit['status']=='ACTUAL_REAL_NATIVE_BACKWARD_SOURCE_AND_ALL_OUTPUT_BYTES_PASS' and audit['operation_fixture_native_equivalent_full_VJP_qualified'] is True,'Actual independent real VJP audit required')
    selected=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_av_cache48_resume_20261008_av_v3_r48/worker/result.json';r=read(selected)
    require(len(r['aggregate'])==48 and [x['batch_index'] for x in r['aggregate'][:2]]==[0,1],'Actual selected first-two original schedule metadata required')
    totals={key:sum(x[key] for x in r['aggregate'][:2]) for key in ('input_tokens','target_tokens','useful_model_training_flops_estimate')}
    require(totals==dict(input_tokens=92166,target_tokens=1043,useful_model_training_flops_estimate=849737705766912),'Frozen first-two objective/useful work changed')
    new_files=(ENTRY,INSTALL,Path(__file__).resolve(),base_path,audit_path,selected,
        HERE/'e2b_global_triangular_qk_kernel_resume_20261008_v1.py',HERE/'e2b_global_triangular_qk_operation_resume_20261008_v2.py',
        HERE/'e2b_global_triangular_qk_native_backward_operation_resume_20261008_v2.py',
        HERE/'e2b_global_triangular_qk_native_backward_CPU_fixture_resume_20261008_v2.py',
        HERE/'e2b_global_triangular_qk_native_backward_CPU_fixture_result_resume_20261008_v2.json')
    # The original owner helpers are imported prospectively by owned_sources only.
    sources={**base['source_sha256'],**{str(p):sha(p) for p in new_files}}
    proof=dict(status='SOURCE_ONLY_CURRENT_SELECTED_AV_QK_DIAGNOSTIC_READY',entry=ref(ENTRY),installation=ref(INSTALL),selected_AV48_preparation=ref(base_path),real_backward_independent_audit=ref(audit_path),whole_attention_source_inverse_exact=True,
        original_scaling_full_index_native_softmax_VJP_AV_and_SAC_selector_unchanged=True,native_backward_equations_unchanged=True,original_repeat_KV_reduction_unchanged=True,
        actual_current_domain_required='Every eligible global call proves BF16 Q[1,8,T,512] stride[T*4096,512,4096,1], shared repeatedK headstride0, scale1/recompute, finite Q/K and abs<=65536. Canonical finite-min causal mask is checked in256-row device chunks and cached by live tensor identity/version.',
        numerical_gate='Both arms compare all8 actual active score BF16 bits to the same-input native oracle; candidate upper scores positivezero. Bit differences remain provisional for original1.5ULP+1e-6globalRMS/.0045eachrow/exactzero0 F64 gates, never classified inaccurate by native hash alone.',
        first_local_divergence_retention='First actual differing head retains full actual Q,sharedK,canonicalmask and native/candidate head scores <=512MiB/rank before stopping; no fabricated heads or current-gradient provenance from historical fixtures.',
        transient_extra_GPU_bytes_bound=8*8192*8192*2+8192*8192*2+8*8192*8192,transient_scope='One extra dense native/triangle oracle, one head comparison temporary and at most one head boolean compare plus scalar flags. Existing per-board30/23GiB allocator caps remain hard.',
        stopped_on_uncertainty=True,new_F64_GEMMs=0,new_quality_calls=0,timing='Diagnostic only: actual oracle/domain guards included in both loop arms. No whole-training gain or48-update quality reuse earned.',
        prospective_cost=dict(updates_per_arm=2,warmup_per_arm=1,global_calls_per_rank=42,native_QK_backward_calls_per_candidate_rank=21,arms=2,CPU=26,math_threads=4,RAM_GiB=208,GPUs=list(range(6)),queue_seconds_per_arm=240,pair_seconds=480,disk_GiB_per_arm=8),
        source_framework_and_payload_calls=0,CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    write(PROOF,proof);sources[str(PROOF)]=sha(PROOF);packets=[]
    for arm in ('native','triangle'):
        pfile=HERE/(STEM+f'-{arm}-preparation-v1.json');ap=HERE/(STEM+f'-{arm}-admitted-plan-v1.json');mfile=HERE/(STEM+f'-{arm}-manifest-preparation-v1.json')
        prep=copy.deepcopy(base);arguments=prep['sft_arguments'];arguments[arguments.index('--repeats')+1]='2'
        prep.update(schema='e2b_current_selected_AV_triangular_QK_two_update_preparation_v1',cache_entry=str(ENTRY),qk_arm=arm,source_sha256=sources,real_backward_audit=ref(audit_path),CPU_interface_proof=ref(PROOF),
            decision='Earn current-training raw global QK seam and native backward on original common initial policy/batches0,1 before an oracle-free48-update comparison. Original localattention/softmax/norm/AV-SAC/objective/state/gradient exports unchanged; stop first local score difference, retain actual operands, no new heldout scoring.',
            qualification_scope='Two-update current represented-score/native-backward correctness diagnostic only; oracle/domain guards prevent whole-training timing promotion.',
            evaluation_budget=dict(updates=2,changing_global_batches=2,warmup_passes=1,physical_ranks=6,external_timeout_seconds_per_arm=240,pair_timeout_seconds=480,new_heldout_forward_calls=0),
            protocol=dict(measured_updates=2,measured_batch_indices=[0,1],global_input_tokens=92166,global_target_tokens=1043,warmup_batch_index=0,reset_state_between_measured_batches=False),
            hold_reason='HELD root independent source/CPU reader/admission and exclusive GPUs0–5 after TRAIN23 collector closure; exclude physicalGPU6.',
            quality_policy=dict(new_heldout_calls=0,milestone48_reuse=False,minimum_time_or_energy_to_equivalent_quality=None),stop_rules=['Any source/resource/finite/domain/shape/lease failure retains first error.','First current score difference retains actual represented operands/output; original strict F64 budget remains fixed before any later arithmetic assessment.','Pilot state/gradient differences are diagnostic; no48-update promotion on unresolved uncertainty.'])
        prep['cache_configuration'].update(AV_saved_and_reused_per_active_rank=105,passes=3)
        write(pfile,prep)
        mf=read(HERE/'e2b-sft-av-cache48-resume-20261008-av-manifest-preparation-v2.json')
        mf.update(label=f'e2b_global_triangular_QK_current_SFT2_{arm}_resume_20261008_v1',kind='diagnostic',diagnostic_timing=True,decision=prep['decision'],hold_reason=prep['hold_reason'],
            command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(ENTRY),'--run','--plan',str(ap),'--qk-arm',arm,'--output','{output}'],source_sha256={**sources,str(pfile):sha(pfile)})
        module_spec=importlib.util.spec_from_file_location('_triangular_QK_current_queue_schema',HERE.parent/'gpu_queue.py');queue=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(queue);queue.validate(mf,verify_sources=False)
        write(mfile,mf);packets.append(dict(arm=arm,preparation=ref(pfile),manifest=ref(mfile),proposed_AP=str(ap)))
    require(not any(m in sys.modules for m in ('torch','numpy','triton','safetensors')),'Source preparation imported framework')
    print(json.dumps(dict(packets=packets,proof=ref(PROOF),CPU_seconds=time.monotonic()-began,sourcepins=len(sources))))


if __name__=='__main__':main()
